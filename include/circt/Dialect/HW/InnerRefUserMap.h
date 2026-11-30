//===- InnerRefUserMap.h - Inner reference user map ------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file declares InnerRefUserMap, an inner-ref analogue of
// mlir::SymbolUserMap, and the walk primitives it is built on.
//
// What counts as a use.
//
// An operation "holds" an InnerRefAttr if the attribute is reachable, through
// attribute and type sub-elements, from one of these places on the operation
// itself:
//   - the discardable attribute dictionary,
//   - the inherent attributes (properties exposed as attributes),
//   - when types are walked: the result types, and the argument types of every
//     block in the operation's own regions.
// These are exactly the places that
// `AttrTypeReplacer::replaceElementsIn(op, /*replaceAttrs=*/true,
// /*replaceLocs=*/false, /*replaceTypes=*/walkTypes)` rewrites, so every use
// found here can also be rewritten here.
// A value's type belongs to the operation that defines it (results) or to the
// operation whose region holds the block (block arguments).
// An operation that only consumes such a value, for example kanagawa.get_port
// reading its operand's !kanagawa.scoperef type, is not a user.
//
// What is not a use.
//
// References held in any of these forms are invisible to the walk, are not
// recorded, and are not rewritten:
//   - inside an attribute or type that does not expose the reference as a
//     sub-element (for example builtin.distinct, an opaque attribute, or an
//     attribute with hand-written storage that does not implement
//     walkImmediateSubElements),
//   - encoded in a string (for example the text of a verbatim operation),
//   - split into a scope and a FlatSymbolRefAttr instead of an InnerRefAttr
//     (for example kanagawa.get_var's variable name),
//   - in operation properties that are not exposed as inherent attributes,
//   - in locations,
//   - in types, when the walk is built with `walkTypes` false.
// Whether a reference resolves is not part of the definition.
// Dangling references are uses like any other.
//
// Namespaces.
//
// A key names its module by symbol name only.
// The map does not know which InnerRefNamespace a reference is resolved in, so
// references held under two namespaces that define the same module name share
// a key.
// Build the map over one namespace, or over a container whose nested
// namespaces have disjoint module names.
//
// Composition with mlir::SymbolUserMap.
//
// An InnerRefAttr nests a FlatSymbolRefAttr, so the MLIR symbol machinery sees
// every holder as a user of the module symbol.
// Renaming a module with SymbolTable::rename rewrites the module half of the
// inner references it can reach.
// It cannot reach references in types (it never replaces types), references
// held by the symbol table operation itself, or references held outside the
// symbol table's scope.
// This map is the authority for every InnerRefAttr, including its module half:
// after a module rename, call `notifyModuleRenamed`, which rewrites whatever
// the symbol machinery left behind and rekeys.
//
// mlir::SymbolUserMap is keyed by the symbol operation, so a rename does not
// invalidate its keys.
// SymbolUserMap::replaceAllUsesWith cannot perform a rename, though: it
// searches the users for the symbol's current name, then moves them to
// whatever the new name resolves to.
// Called before the definition is renamed, it rewrites the users and moves
// them to a null key; called after, it rewrites nothing.
// `renameModule` renames against a SymbolTableCollection, a SymbolUserMap and
// this map without that call, and leaves all three consistent.
//
// SymbolUserMap has no API to add or remove users.
// Any mutation that changes which module an inner reference names, or that
// inserts or erases a holder, leaves a SymbolUserMap built before it stale.
// This map does not attempt to repair a SymbolUserMap.
//
//===----------------------------------------------------------------------===//

#ifndef CIRCT_DIALECT_HW_INNERREFUSERMAP_H
#define CIRCT_DIALECT_HW_INNERREFUSERMAP_H

#include "circt/Dialect/HW/HWAttributes.h"
#include "circt/Dialect/HW/InnerSymbolTable.h"
#include "circt/Support/LLVM.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SetVector.h"

namespace circt {
namespace hw {

//===----------------------------------------------------------------------===//
// Walk primitives
//===----------------------------------------------------------------------===//

/// Invoke `callback` once for each distinct InnerRefAttr held by `op` itself.
/// Operations nested in `op`'s regions are not visited.
/// See the file comment for which places on `op` are searched.
void walkInnerRefs(Operation *op,
                   llvm::function_ref<void(InnerRefAttr)> callback,
                   bool walkTypes = true);

/// One InnerRefAttr held by one operation.
struct InnerRefUse {
  Operation *user;
  InnerRefAttr ref;
};

/// Collect every InnerRefAttr held by `root` or by any operation nested under
/// it.
/// Each (user, ref) pair appears once.
/// Users appear in pre-order (`root` first), and the refs of one user appear in
/// walk order, independent of threading.
/// Subtrees are walked in parallel when the context allows it.
SmallVector<InnerRefUse> collectInnerRefUses(Operation *root,
                                             bool walkTypes = true);

//===----------------------------------------------------------------------===//
// InnerRefUserMap
//===----------------------------------------------------------------------===//

/// A map from each InnerRefAttr to the operations that hold it, within the
/// operations nested under (and including) a root operation.
///
/// Keys are the uniqued InnerRefAttrs themselves, not resolved targets: the map
/// is built without symbol tables, and dangling references are keys like any
/// other.
/// A secondary index maps a module name to every key whose module half names
/// it.
///
/// The map is consistent with the IR when it equals a map freshly built over
/// the same root; `verify` checks that.
/// It stays consistent as long as every change to the IR that adds, removes or
/// rewrites an InnerRefAttr under the root is either made through a mutation
/// method of this class or reported through a notification method.
/// Moving an operation within the root needs no notification.
///
/// Iteration orders are deterministic.
/// After construction, users of a key appear in pre-order.
/// After incremental updates, a newly recorded user is appended.
///
/// Queries may run concurrently with each other, but not with mutations or
/// notifications.
class InnerRefUserMap {
public:
  /// Index every InnerRefAttr held by `root` or by any operation nested under
  /// it.
  /// `root` is typically an InnerRefNamespace such as firrtl.circuit or a
  /// builtin.module of HW modules, or a container of one.
  explicit InnerRefUserMap(Operation *root, bool walkTypes = true);

  InnerRefUserMap(const InnerRefUserMap &) = delete;
  InnerRefUserMap &operator=(const InnerRefUserMap &) = delete;
  InnerRefUserMap(InnerRefUserMap &&) = default;
  InnerRefUserMap &operator=(InnerRefUserMap &&) = default;

  /// Return the root this map was built over.
  Operation *getRoot() const { return root; }

  /// Return true if types are searched for references.
  bool walksTypes() const { return walkTypes; }

  //===--------------------------------------------------------------------===//
  // Queries
  //===--------------------------------------------------------------------===//

  /// Return the operations that hold `ref`.
  /// Each user appears once, however many times it holds `ref`.
  ArrayRef<Operation *> getUsers(InnerRefAttr ref) const;

  /// Return true if no operation holds `ref`.
  bool useEmpty(InnerRefAttr ref) const { return !users.count(ref); }

  /// Return every held InnerRefAttr whose module half is `moduleName`.
  ArrayRef<InnerRefAttr> getRefsInto(StringAttr moduleName) const;

  /// Return every held InnerRefAttr whose module half names `module`.
  /// `module` must be a symbol.
  ArrayRef<InnerRefAttr> getRefsInto(Operation *module) const;

  /// Return the InnerRefAttrs held by `user` itself.
  ArrayRef<InnerRefAttr> getRefsHeldBy(Operation *user) const;

  /// Return the names of all modules with at least one held reference, sorted
  /// by name.
  SmallVector<StringAttr> getReferencedModules() const;

  /// Return the number of distinct held InnerRefAttrs.
  size_t getNumRefs() const { return users.size(); }

  /// Return the number of operations holding at least one InnerRefAttr.
  size_t getNumUsers() const { return heldBy.size(); }

  /// Return the InnerRefAttr that names `target`, or null if `target` carries
  /// no inner symbol or is not inside an InnerSymbolTable operation.
  /// This reads the definition directly and needs no symbol tables.
  static InnerRefAttr getInnerRefFor(const InnerSymTarget &target);

  /// Return the operations that hold a reference to `target`.
  /// Empty if `target` carries no inner symbol.
  ArrayRef<Operation *> getUsers(const InnerSymTarget &target) const;

  /// Return true if nothing holds a reference to `target`.
  bool useEmpty(const InnerSymTarget &target) const {
    return getUsers(target).empty();
  }

  /// Return the operations that hold a reference to any inner symbol defined by
  /// `op` itself, on any field.
  /// Port symbols of a module are not included; query each port's target.
  /// Each user appears once.
  SmallVector<Operation *> getUsersOfAnySymbolOn(Operation *op) const;

  /// Return every held InnerRefAttr that does not resolve in `ns`, in the order
  /// of `getReferencedModules` and then `getRefsInto`.
  /// A reference whose module half names a symbol that is not an
  /// InnerSymbolTable operation is dangling.
  SmallVector<InnerRefAttr> getDanglingRefs(const InnerRefNamespace &ns) const;

  //===--------------------------------------------------------------------===//
  // Mutation
  //===--------------------------------------------------------------------===//

  /// Rewrite every held `from` to `to`, and record the users under `to`.
  /// Only the users of `from` are visited.
  /// Does nothing if `from` equals `to`.
  void replaceAllUsesWith(InnerRefAttr from, InnerRefAttr to);

  /// Apply every `from -> to` pair in one simultaneous rewrite.
  /// A user holding `a`, given `a -> b` and `b -> c`, ends up holding `b`.
  /// Each affected user is rewritten and re-indexed once.
  /// Each `from` must appear at most once.
  void
  replaceAllUsesWith(ArrayRef<std::pair<InnerRefAttr, InnerRefAttr>> pairs);

  //===--------------------------------------------------------------------===//
  // Notifications
  //===--------------------------------------------------------------------===//

  /// `op` and every operation nested under it are now under the root: index
  /// them.
  /// Calling this for an operation that is already indexed re-indexes it.
  void notifyOpInserted(Operation *op);

  /// `op` and every operation nested under it are about to be erased or moved
  /// out of the root: forget them.
  /// Must be called while `op` is still valid.
  void notifyOpErased(Operation *op);

  /// The attributes or types held by `op` itself changed: re-index `op`.
  /// Nested operations are not re-indexed.
  void notifyOpModified(Operation *op);

  /// Every reference into module `oldName` must now name `newName`, keeping
  /// its inner name.
  /// Rewrites every holder that still names `oldName` and rekeys.
  /// Correct whether or not the symbol machinery already rewrote some or all
  /// holders, and whether or not the module itself was renamed yet.
  /// Also serves to retarget all references from one module to another.
  void notifyModuleRenamed(StringAttr oldName, StringAttr newName);

  //===--------------------------------------------------------------------===//
  // Checking
  //===--------------------------------------------------------------------===//

  /// Rebuild the map from the IR and compare it with this one, ignoring order.
  /// On a difference, emits an error on the root naming the first difference
  /// found and returns failure.
  LogicalResult verify() const;

private:
  using UserList = llvm::SmallSetVector<Operation *, 2>;
  using RefList = llvm::SetVector<InnerRefAttr>;

  /// Record that `user` holds exactly `refs`, replacing what was recorded.
  void setHeldRefs(Operation *user, ArrayRef<InnerRefAttr> refs);

  /// Forget everything recorded for `user`.
  void forgetUser(Operation *user);

  /// Add `user` under `ref`.
  void addUse(Operation *user, InnerRefAttr ref);

  /// Remove `user` from under `ref`.
  void removeUse(Operation *user, InnerRefAttr ref);

  /// Re-walk `user` and record what it holds now.
  void reindex(Operation *user);

  Operation *root;
  bool walkTypes;

  /// Each held ref to the operations holding it.
  DenseMap<InnerRefAttr, UserList> users;

  /// Each module name to the held refs whose module half names it.
  DenseMap<StringAttr, RefList> refsInto;

  /// Each user to the refs it holds, in walk order.
  DenseMap<Operation *, SmallVector<InnerRefAttr, 1>> heldBy;
};

//===----------------------------------------------------------------------===//
// Composition with the module symbol machinery
//===----------------------------------------------------------------------===//

/// Rename the symbol operation `module` to `newName` and update every reference
/// to it, keeping `symbolTables`, `symbolUsers` and `innerRefUsers` consistent.
/// Only the users recorded in the two maps are visited; there is no walk over
/// the scope.
/// Preconditions:
///   - `module` is directly nested in a symbol table, and its references are
///     flat or rooted at it (`@module` or `@module::@...`), as for modules in
///     a circuit or a builtin.module,
///   - `symbolUsers` lists every user of `module`,
///   - `innerRefUsers` is consistent with the IR.
/// Steps, in order:
///   1. rename `module` in its parent's table in `symbolTables`,
///   2. rewrite the references to the old name held by each user that
///      `symbolUsers` records for `module`; those users stay keyed by
///      `module`, so `symbolUsers` remains correct,
///   3. `innerRefUsers.notifyModuleRenamed`, which rewrites the inner
///      references that no symbol user holds (types, the symbol table op's own
///      attributes, holders outside the table's scope) and rekeys.
/// Fails without changing anything if `newName` is already defined in the
/// parent symbol table.
LogicalResult renameModule(Operation *module, StringAttr newName,
                           mlir::SymbolTableCollection &symbolTables,
                           const mlir::SymbolUserMap &symbolUsers,
                           InnerRefUserMap &innerRefUsers);

} // namespace hw
} // namespace circt

#endif // CIRCT_DIALECT_HW_INNERREFUSERMAP_H
