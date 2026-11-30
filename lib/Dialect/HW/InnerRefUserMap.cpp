//===- InnerRefUserMap.cpp - Inner reference user map ---------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements InnerRefUserMap and the inner reference walks.
//
//===----------------------------------------------------------------------===//

#include "circt/Dialect/HW/InnerRefUserMap.h"
#include "circt/Dialect/HW/HWOpInterfaces.h"
#include "mlir/IR/AttrTypeSubElements.h"
#include "mlir/IR/Threading.h"
#include "llvm/ADT/STLExtras.h"

using namespace circt;
using namespace hw;

//===----------------------------------------------------------------------===//
// Walk primitives
//===----------------------------------------------------------------------===//

void circt::hw::walkInnerRefs(Operation *op,
                              llvm::function_ref<void(InnerRefAttr)> callback,
                              bool walkTypes) {
  // One walker per operation: it visits each distinct sub-element once, so
  // each distinct reference is reported once.
  mlir::AttrTypeWalker walker;
  walker.addWalk([&](InnerRefAttr ref) {
    callback(ref);
    // The sub-elements of an InnerRefAttr cannot hold another one.
    return WalkResult::skip();
  });

  // Mirror AttrTypeReplacer::replaceElementsIn so that every reference found
  // here can be rewritten there.
  auto walk = [&](auto element) {
    walker.walk<mlir::WalkOrder::PreOrder>(element);
  };
  walk(op->getRawDictionaryAttrs());
  if (op->getPropertiesStorageSize())
    op->getName().walkInherentAttrs(
        op, [&](StringRef, Attribute attr) { walk(attr); });

  if (!walkTypes)
    return;
  for (auto result : op->getResults())
    walk(result.getType());
  for (auto &region : op->getRegions())
    for (auto &block : region)
      for (auto arg : block.getArguments())
        walk(arg.getType());
}

/// Return true if the children of `op` should be walked as separate parallel
/// units rather than as one subtree.
static bool shouldSplit(Operation *op) {
  return op->getNumRegions() != 0 &&
         (op->hasTrait<mlir::OpTrait::InnerRefNamespace>() ||
          op->hasTrait<mlir::OpTrait::SymbolTable>());
}

SmallVector<InnerRefUse> circt::hw::collectInnerRefUses(Operation *root,
                                                        bool walkTypes) {
  // A unit is either one operation alone or one operation with its subtree.
  // Units are listed in pre-order, so concatenating their results in order
  // gives the pre-order of the whole tree.
  struct Unit {
    Operation *op;
    bool subtree;
  };
  SmallVector<Unit> units;
  auto addUnits = [&](Operation *op, auto &self) -> void {
    if (!shouldSplit(op)) {
      units.push_back({op, true});
      return;
    }
    units.push_back({op, false});
    for (auto &region : op->getRegions())
      for (auto &block : region)
        for (auto &child : block)
          self(&child, self);
  };
  addUnits(root, addUnits);

  SmallVector<SmallVector<InnerRefUse, 0>> results(units.size());
  auto walkUnit = [&](size_t i) {
    auto &result = results[i];
    auto visit = [&](Operation *op) {
      walkInnerRefs(
          op, [&](InnerRefAttr ref) { result.push_back({op, ref}); },
          walkTypes);
    };
    if (!units[i].subtree)
      return visit(units[i].op);
    units[i].op->walk<mlir::WalkOrder::PreOrder>(visit);
  };
  mlir::parallelFor(root->getContext(), 0, units.size(), walkUnit);

  SmallVector<InnerRefUse> uses;
  size_t total = 0;
  for (auto &result : results)
    total += result.size();
  uses.reserve(total);
  for (auto &result : results)
    uses.append(result.begin(), result.end());
  return uses;
}

//===----------------------------------------------------------------------===//
// InnerRefUserMap: construction and queries
//===----------------------------------------------------------------------===//

InnerRefUserMap::InnerRefUserMap(Operation *root, bool walkTypes)
    : root(root), walkTypes(walkTypes) {
  assert(root && "expected a root operation");
  // Uses of one user are contiguous in the collected list.
  for (auto [user, ref] : collectInnerRefUses(root, walkTypes)) {
    heldBy[user].push_back(ref);
    addUse(user, ref);
  }
}

ArrayRef<Operation *> InnerRefUserMap::getUsers(InnerRefAttr ref) const {
  auto it = users.find(ref);
  if (it == users.end())
    return {};
  return it->second.getArrayRef();
}

ArrayRef<InnerRefAttr>
InnerRefUserMap::getRefsInto(StringAttr moduleName) const {
  auto it = refsInto.find(moduleName);
  if (it == refsInto.end())
    return {};
  return it->second.getArrayRef();
}

ArrayRef<InnerRefAttr> InnerRefUserMap::getRefsInto(Operation *module) const {
  auto name = SymbolTable::getSymbolName(module);
  assert(name && "expected a symbol operation");
  return getRefsInto(name);
}

ArrayRef<InnerRefAttr> InnerRefUserMap::getRefsHeldBy(Operation *user) const {
  auto it = heldBy.find(user);
  if (it == heldBy.end())
    return {};
  return it->second;
}

SmallVector<StringAttr> InnerRefUserMap::getReferencedModules() const {
  auto modules = llvm::to_vector(llvm::make_first_range(refsInto));
  llvm::sort(modules, [](StringAttr a, StringAttr b) {
    return a.getValue() < b.getValue();
  });
  return modules;
}

InnerRefAttr InnerRefUserMap::getInnerRefFor(const InnerSymTarget &target) {
  assert(target && "expected a valid target");
  auto name = InnerSymbolTable::getInnerSymbol(target);
  if (!name)
    return {};
  // Ports are defined on the module itself.
  Operation *table = target.getOp();
  if (!target.isPort())
    table = table->getParentWithTrait<mlir::OpTrait::InnerSymbolTable>();
  if (!table)
    return {};
  auto moduleName =
      table->getAttrOfType<StringAttr>(SymbolTable::getSymbolAttrName());
  if (!moduleName)
    return {};
  return InnerRefAttr::get(moduleName, name);
}

ArrayRef<Operation *>
InnerRefUserMap::getUsers(const InnerSymTarget &target) const {
  auto ref = getInnerRefFor(target);
  if (!ref)
    return {};
  return getUsers(ref);
}

SmallVector<Operation *>
InnerRefUserMap::getUsersOfAnySymbolOn(Operation *op) const {
  llvm::SetVector<Operation *> result;
  auto symOp = dyn_cast<InnerSymbolOpInterface>(op);
  if (!symOp)
    return {};
  auto symAttr = symOp.getInnerSymAttr();
  if (!symAttr)
    return {};
  for (auto prop : symAttr) {
    auto target = InnerSymTarget(op, prop.getFieldID());
    for (auto *user : getUsers(target))
      result.insert(user);
  }
  return result.takeVector();
}

SmallVector<InnerRefAttr>
InnerRefUserMap::getDanglingRefs(const InnerRefNamespace &ns) const {
  SmallVector<InnerRefAttr> dangling;
  for (auto moduleName : getReferencedModules()) {
    auto *module = ns.symTable.lookup(moduleName);
    // A non-module symbol cannot be looked into.
    bool isTable =
        module && module->hasTrait<mlir::OpTrait::InnerSymbolTable>();
    for (auto ref : getRefsInto(moduleName))
      if (!isTable ||
          !ns.innerSymTables.getInnerSymbolTable(module).lookup(ref.getName()))
        dangling.push_back(ref);
  }
  return dangling;
}

//===----------------------------------------------------------------------===//
// InnerRefUserMap: index maintenance
//===----------------------------------------------------------------------===//

void InnerRefUserMap::addUse(Operation *user, InnerRefAttr ref) {
  auto [it, inserted] = users.try_emplace(ref);
  it->second.insert(user);
  if (inserted)
    refsInto[ref.getModule()].insert(ref);
}

void InnerRefUserMap::removeUse(Operation *user, InnerRefAttr ref) {
  auto it = users.find(ref);
  assert(it != users.end() && "removing a use that was not recorded");
  it->second.remove(user);
  if (!it->second.empty())
    return;
  users.erase(it);

  auto modIt = refsInto.find(ref.getModule());
  assert(modIt != refsInto.end() && "key missing from the module index");
  modIt->second.remove(ref);
  if (modIt->second.empty())
    refsInto.erase(modIt);
}

void InnerRefUserMap::setHeldRefs(Operation *user,
                                  ArrayRef<InnerRefAttr> refs) {
  auto it = heldBy.find(user);
  if (it == heldBy.end()) {
    if (refs.empty())
      return;
    for (auto ref : refs)
      addUse(user, ref);
    heldBy.try_emplace(user, refs.begin(), refs.end());
    return;
  }

  // Touch only the keys that changed, so that the position of `user` in the
  // user lists of unchanged keys is kept.
  auto &old = it->second;
  for (auto ref : old)
    if (!llvm::is_contained(refs, ref))
      removeUse(user, ref);
  for (auto ref : refs)
    if (!llvm::is_contained(old, ref))
      addUse(user, ref);

  if (refs.empty()) {
    heldBy.erase(it);
    return;
  }
  old.assign(refs.begin(), refs.end());
}

void InnerRefUserMap::forgetUser(Operation *user) { setHeldRefs(user, {}); }

void InnerRefUserMap::reindex(Operation *user) {
  SmallVector<InnerRefAttr, 4> refs;
  walkInnerRefs(
      user, [&](InnerRefAttr ref) { refs.push_back(ref); }, walkTypes);
  setHeldRefs(user, refs);
}

//===----------------------------------------------------------------------===//
// InnerRefUserMap: mutation
//===----------------------------------------------------------------------===//

void InnerRefUserMap::replaceAllUsesWith(InnerRefAttr from, InnerRefAttr to) {
  replaceAllUsesWith({{from, to}});
}

void InnerRefUserMap::replaceAllUsesWith(
    ArrayRef<std::pair<InnerRefAttr, InnerRefAttr>> pairs) {
  DenseMap<InnerRefAttr, InnerRefAttr> mapping;
  llvm::SetVector<Operation *> affected;
  for (auto [from, to] : pairs) {
    assert(from && to && "expected non-null references");
    [[maybe_unused]] bool inserted = mapping.try_emplace(from, to).second;
    assert(inserted && "each source reference may appear only once");
    if (from == to)
      continue;
    for (auto *user : getUsers(from))
      affected.insert(user);
  }
  if (affected.empty())
    return;

  mlir::AttrTypeReplacer replacer;
  replacer.addReplacement([&](InnerRefAttr ref) {
    // The replacement is final: it is not itself looked up again.
    return std::make_pair(Attribute(mapping.lookup_or(ref, ref)),
                          WalkResult::skip());
  });
  for (auto *user : affected) {
    replacer.replaceElementsIn(user, /*replaceAttrs=*/true,
                               /*replaceLocs=*/false,
                               /*replaceTypes=*/walkTypes);
    reindex(user);
  }
}

//===----------------------------------------------------------------------===//
// InnerRefUserMap: notifications
//===----------------------------------------------------------------------===//

void InnerRefUserMap::notifyOpInserted(Operation *op) {
  op->walk<mlir::WalkOrder::PreOrder>(
      [&](Operation *nested) { reindex(nested); });
}

void InnerRefUserMap::notifyOpErased(Operation *op) {
  op->walk([&](Operation *nested) { forgetUser(nested); });
}

void InnerRefUserMap::notifyOpModified(Operation *op) { reindex(op); }

void InnerRefUserMap::notifyModuleRenamed(StringAttr oldName,
                                          StringAttr newName) {
  if (oldName == newName)
    return;
  SmallVector<std::pair<InnerRefAttr, InnerRefAttr>> pairs;
  for (auto ref : getRefsInto(oldName))
    pairs.push_back({ref, InnerRefAttr::get(newName, ref.getName())});
  replaceAllUsesWith(pairs);
}

//===----------------------------------------------------------------------===//
// InnerRefUserMap: checking
//===----------------------------------------------------------------------===//

/// Print `op` briefly, for diagnostics.
static std::string describe(Operation *op) {
  std::string result;
  llvm::raw_string_ostream os(result);
  os << "'" << op->getName() << "'";
  if (auto name =
          op->getAttrOfType<StringAttr>(SymbolTable::getSymbolAttrName()))
    os << " @" << name.getValue();
  return result;
}

LogicalResult InnerRefUserMap::verify() const {
  InnerRefUserMap fresh(root, walkTypes);

  auto fail = [&](const Twine &message) {
    root->emitError("inner ref user map is out of date: ") << message;
    return failure();
  };
  auto refString = [](InnerRefAttr ref) {
    return ("@" + ref.getModule().getValue() + "::@" + ref.getName().getValue())
        .str();
  };

  // Return true if `ref` is recorded in `map` with exactly the users in `list`.
  auto sameUsers = [](const InnerRefUserMap &map, InnerRefAttr ref,
                      const UserList &list, Operation *&missing) {
    auto it = map.users.find(ref);
    for (auto *user : list) {
      if (it == map.users.end() || !it->second.contains(user)) {
        missing = user;
        return false;
      }
    }
    return true;
  };

  // Every recorded use must exist in the IR, and every use in the IR must be
  // recorded.
  Operation *missing = nullptr;
  for (auto &[ref, list] : users)
    if (!sameUsers(fresh, ref, list, missing))
      return fail("recorded user " + describe(missing) + " does not hold " +
                  refString(ref));
  for (auto &[ref, list] : fresh.users)
    if (!sameUsers(*this, ref, list, missing))
      return fail(describe(missing) + " holds " + refString(ref) +
                  " but is not recorded as a user");

  // The secondary indices must agree with the primary one.
  if (refsInto.size() != fresh.refsInto.size())
    return fail("module index has " + Twine(refsInto.size()) +
                " modules, expected " + Twine(fresh.refsInto.size()));
  for (auto &[module, refs] : fresh.refsInto) {
    auto it = refsInto.find(module);
    if (it == refsInto.end() || it->second.size() != refs.size() ||
        !llvm::all_of(
            refs, [&](InnerRefAttr ref) { return it->second.contains(ref); }))
      return fail("module index entry for @" + module.getValue() + " is wrong");
  }
  if (heldBy.size() != fresh.heldBy.size())
    return fail("user index has " + Twine(heldBy.size()) + " users, expected " +
                Twine(fresh.heldBy.size()));
  for (auto &[user, refs] : fresh.heldBy) {
    auto recorded = getRefsHeldBy(user);
    if (recorded.size() != refs.size() ||
        !llvm::all_of(refs, [&](InnerRefAttr ref) {
          return llvm::is_contained(recorded, ref);
        }))
      return fail("user index entry for " + describe(user) + " is wrong");
  }
  return success();
}

//===----------------------------------------------------------------------===//
// Composition with the module symbol machinery
//===----------------------------------------------------------------------===//

LogicalResult circt::hw::renameModule(Operation *module, StringAttr newName,
                                      mlir::SymbolTableCollection &symbolTables,
                                      const mlir::SymbolUserMap &symbolUsers,
                                      InnerRefUserMap &innerRefUsers) {
  auto oldName = SymbolTable::getSymbolName(module);
  assert(oldName && "expected a symbol operation");
  if (oldName == newName)
    return success();

  auto &table = symbolTables.getSymbolTable(module->getParentOp());
  if (table.lookup(newName))
    return failure();

  table.remove(module);
  SymbolTable::setSymbolName(module, newName);
  table.insert(module);
  assert(table.lookup(newName) == module && "rename must not be uniquified");

  // SymbolUserMap::replaceAllUsesWith is not used: it would search for the
  // new name, or rekey the users away from `module`.
  mlir::AttrTypeReplacer replacer;
  replacer.addReplacement([&](SymbolRefAttr ref) {
    if (ref.getRootReference() != oldName)
      return std::make_pair(Attribute(ref), WalkResult::skip());
    return std::make_pair(
        Attribute(SymbolRefAttr::get(newName, ref.getNestedReferences())),
        WalkResult::skip());
  });
  for (auto *user : symbolUsers.getUsers(module)) {
    replacer.replaceElementsIn(user);
    innerRefUsers.notifyOpModified(user);
  }

  innerRefUsers.notifyModuleRenamed(oldName, newName);
  return success();
}
