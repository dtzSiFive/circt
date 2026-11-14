//===- SplitMemoryColors.cpp - Split memories along color lines -----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines the SplitMemoryColors pass, which splits a memory whose
// data has leaves of several layer colors into one memory per color.
//
//===----------------------------------------------------------------------===//

#include "circt/Dialect/FIRRTL/FIRRTLAnnotations.h"
#include "circt/Dialect/FIRRTL/FIRRTLOps.h"
#include "circt/Dialect/FIRRTL/FIRRTLTypes.h"
#include "circt/Dialect/FIRRTL/Passes.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "mlir/Pass/Pass.h"

namespace circt {
namespace firrtl {
#define GEN_PASS_DEF_SPLITMEMORYCOLORS
#include "circt/Dialect/FIRRTL/Passes.h.inc"
} // namespace firrtl
} // namespace circt

using namespace circt;
using namespace firrtl;

namespace {

/// The split of one memory into one memory per color of its data, and the
/// rewrite of every use of the memory's ports onto the parts' ports.  A use
/// is rewritten where it is, so a part's port is driven and read exactly where
/// the memory's was, and the part of the floor color is used exactly as the
/// memory would be if its data had only that part's leaves.
struct MemorySplit {
  MemorySplit(MemOp mem) : mem(mem), builder(mem.getLoc(), mem) {}

  LogicalResult run();

private:
  LogicalResult checkUses(Value value, bool control);
  void rewriteControl(SubfieldOp field, unsigned port);
  void rewriteData(Value value, unsigned port, SmallVectorImpl<unsigned> &path);
  void emitConnects(ImplicitLocOpBuilder &at, FConnectLike connect,
                    bool memoryIsDest, Value other, FIRRTLType type,
                    unsigned port, SmallVectorImpl<unsigned> &path);
  Value access(unsigned part, unsigned port, ArrayRef<unsigned> path);

  MemOp mem;
  /// Inserts next to the parts, where everything it builds dominates every
  /// use of the memory.
  ImplicitLocOpBuilder builder;
  SmallVector<SymbolRefAttr> colors;
  SmallVector<MemOp> parts;
  /// The part of the floor color of the data, which keeps the memory's name,
  /// symbol and annotations, if the data has a leaf of that color.
  std::optional<unsigned> owner;
  DenseMap<std::pair<Value, unsigned>, Value> accessCache;
  DenseSet<Operation *> splitConnects;
  SmallVector<Operation *> toErase;
};

} // namespace

/// Whether a field of a memory port is control, which every part shares,
/// rather than data or a mask, which is divided between the parts.
static bool isControl(StringRef field) {
  return field == "addr" || field == "en" || field == "clk" || field == "wmode";
}

/// The type a value of type `type` whose leaves all have color `color` has in
/// the part of that color.  It is `type` itself unless `type` names a colored
/// alias, which the partition does not keep.
static FIRRTLType getPartType(FIRRTLType type, SymbolRefAttr color) {
  return withColor(getColorPartition(type, color), color);
}

/// Check that every use of `value`, a field of a port or a value within one,
/// is one the rewrite handles.  A data value in one part may be used by
/// anything, since the part's value replaces it; a control field may only be
/// driven, and a data value spanning several parts may only be connected or
/// accessed.
// NOLINTBEGIN(misc-no-recursion)
LogicalResult MemorySplit::checkUses(Value value, bool control) {
  auto type = type_cast<FIRRTLType>(value.getType());
  auto valueColors = getPartitionColors(type);
  if (!control && valueColors.size() == 1 &&
      getPartType(type, valueColors.front()) == type)
    return success();
  for (auto *user : value.getUsers()) {
    if (auto connect = dyn_cast<FConnectLike>(user))
      if (!control || connect.getDest() == value)
        continue;
    if (!control && isa<SubfieldOp, SubindexOp>(user)) {
      if (failed(checkUses(user->getResult(0), control)))
        return failure();
      continue;
    }
    return user->emitError("cannot split the memory '")
           << mem.getName()
           << "' along color lines: this use of its port is neither a "
              "connect nor an access to one of its fields";
  }
  return success();
}
// NOLINTEND(misc-no-recursion)

/// The value at `path` within port `port` of part `part`.  `path` indexes
/// the memory's port type: every part has the same fields in a port, and
/// within the data and the mask only the fields in its partition.
Value MemorySplit::access(unsigned part, unsigned port,
                          ArrayRef<unsigned> path) {
  Value value = parts[part].getResult(port);
  auto &field = accessCache[{value, path.front()}];
  if (!field)
    field = SubfieldOp::create(builder, value, path.front());
  value = field;
  auto type = type_cast<BundleType>(mem.getResult(port).getType())
                  .getElementType(path.front());
  for (auto index : path.drop_front()) {
    auto &cached = accessCache[{value, index}];
    if (auto bundle = type_dyn_cast<BundleType>(type)) {
      if (!cached) {
        unsigned projected = 0;
        for (unsigned i = 0; i != index; ++i)
          if (getColorPartition(bundle.getElementType(i), colors[part]))
            ++projected;
        cached = SubfieldOp::create(builder, value, projected);
      }
      type = bundle.getElementType(index);
    } else {
      if (!cached)
        cached = SubindexOp::create(builder, value, index);
      type = type_cast<FVectorType>(type).getElementType();
    }
    value = cached;
  }
  return value;
}

/// The address, enable, clock and write mode serve every part, so each part's
/// is driven wherever the memory's was.
void MemorySplit::rewriteControl(SubfieldOp field, unsigned port) {
  SmallVector<Value> fields;
  for (unsigned part = 0, e = parts.size(); part != e; ++part)
    fields.push_back(access(part, port, field.getFieldIndex()));
  for (auto *user : llvm::make_early_inc_range(field->getUsers())) {
    auto connect = cast<FConnectLike>(user);
    ImplicitLocOpBuilder after(connect.getLoc(), connect->getBlock(),
                               std::next(connect->getIterator()));
    for (auto [part, partField] : llvm::enumerate(fields))
      if (part != owner)
        ConnectOp::create(after, partField, connect.getSrc());
    if (!owner)
      toErase.push_back(connect);
  }
  if (owner)
    field.replaceAllUsesWith(fields[*owner]);
  toErase.push_back(field);
}

/// Make the uses of `value`, the value at `path` within a data or mask field
/// of port `port`, use the parts instead.  A value whose leaves are all in one
/// part is replaced by the same value of that part; a connect of one that
/// spans several parts is split into a connect per part.
// NOLINTBEGIN(misc-no-recursion)
void MemorySplit::rewriteData(Value value, unsigned port,
                              SmallVectorImpl<unsigned> &path) {
  auto type = type_cast<FIRRTLType>(value.getType());
  auto valueColors = getPartitionColors(type);
  if (valueColors.size() == 1 &&
      getPartType(type, valueColors.front()) == type) {
    value.replaceAllUsesWith(access(
        llvm::find(colors, valueColors.front()) - colors.begin(), port, path));
    toErase.push_back(value.getDefiningOp());
    return;
  }
  // Users are visited in the order they were written.
  SmallVector<Operation *> users(value.getUsers());
  for (auto *user : llvm::reverse(users)) {
    if (auto subfield = dyn_cast<SubfieldOp>(user)) {
      path.push_back(subfield.getFieldIndex());
      rewriteData(subfield, port, path);
      path.pop_back();
      continue;
    }
    if (auto subindex = dyn_cast<SubindexOp>(user)) {
      path.push_back(subindex.getIndex());
      rewriteData(subindex, port, path);
      path.pop_back();
      continue;
    }
    // A connect between two ports of this memory is split once, from the
    // first port; the accesses it makes into the second are rewritten with
    // the second.
    auto connect = cast<FConnectLike>(user);
    if (!splitConnects.insert(connect).second)
      continue;
    bool memoryIsDest = connect.getDest() == value;
    ImplicitLocOpBuilder at(connect.getLoc(), connect);
    toErase.push_back(connect);
    // Invalidating the data invalidates each part's share whole, as it would
    // invalidate the memory's.
    if (auto invalid = connect.getSrc().getDefiningOp<InvalidValueOp>();
        invalid && memoryIsDest) {
      for (auto [part, color] : llvm::enumerate(colors)) {
        if (!getColorPartition(type, color))
          continue;
        auto dest = access(part, port, path);
        auto src = InvalidValueOp::create(at, dest.getType());
        if (isa<MatchingConnectOp>(connect))
          MatchingConnectOp::create(at, dest, src);
        else
          ConnectOp::create(at, dest, src);
      }
      if (invalid->hasOneUse())
        toErase.push_back(invalid);
      continue;
    }
    emitConnects(at, connect, memoryIsDest,
                 memoryIsDest ? connect.getSrc() : connect.getDest(), type,
                 port, path);
  }
  toErase.push_back(value.getDefiningOp());
}

/// Connect the parts' values at `path` with `other`, the value of type `type`
/// that `connect` connected with the memory's, descending to where a subtree
/// lies in one part.  The data of a memory is passive, so no field is flipped.
void MemorySplit::emitConnects(ImplicitLocOpBuilder &at, FConnectLike connect,
                               bool memoryIsDest, Value other, FIRRTLType type,
                               unsigned port, SmallVectorImpl<unsigned> &path) {
  auto typeColors = getPartitionColors(type);
  if (typeColors.size() == 1) {
    Value mine = access(llvm::find(colors, typeColors.front()) - colors.begin(),
                        port, path);
    Value dest = memoryIsDest ? mine : other;
    Value src = memoryIsDest ? other : mine;
    if (isa<MatchingConnectOp>(connect))
      MatchingConnectOp::create(at, dest, src);
    else
      ConnectOp::create(at, dest, src);
    return;
  }
  if (auto bundle = type_dyn_cast<BundleType>(type)) {
    for (auto [index, element] : llvm::enumerate(bundle.getElements())) {
      path.push_back(index);
      emitConnects(at, connect, memoryIsDest,
                   SubfieldOp::create(at, other, index), element.type, port,
                   path);
      path.pop_back();
    }
    return;
  }
  auto vector = type_cast<FVectorType>(type);
  for (unsigned index = 0, e = vector.getNumElements(); index != e; ++index) {
    path.push_back(index);
    emitConnects(at, connect, memoryIsDest,
                 SubindexOp::create(at, other, index), vector.getElementType(),
                 port, path);
    path.pop_back();
  }
}
// NOLINTEND(misc-no-recursion)

LogicalResult MemorySplit::run() {
  auto dataType = mem.getDataType();
  // A debug port reads the memory as one array, and an initialization file
  // holds words of the whole data type; neither has a part of its own.
  for (auto port : mem.getResults())
    if (type_isa<RefType>(port.getType()))
      return mem.emitError("cannot split a memory with a debug port along "
                           "color lines");
  if (mem.getInitAttr())
    return mem.emitError("cannot split a memory with an initialization file "
                         "along color lines: each of its words holds data of "
                         "every color");

  // The part of the floor color is the memory with every more colored leaf
  // deleted, so it keeps the memory's name, symbol and annotations.  With no
  // such part, nothing can own them.
  colors = getPartitionColors(dataType);
  auto floor = getFloorColor(dataType);
  if (auto *it = llvm::find(colors, floor); it != colors.end())
    owner = it - colors.begin();
  if (!owner && mem.getInnerSymAttr())
    return mem.emitError("cannot split a memory with an inner symbol along "
                         "color lines: no part of the split owns the symbol");
  bool annotated = !mem.getAnnotations().empty() ||
                   llvm::any_of(mem.getPortAnnotations(), [](Attribute annos) {
                     return !cast<ArrayAttr>(annos).empty();
                   });
  if (!owner && annotated)
    return mem.emitError("cannot split an annotated memory along color lines: "
                         "no part of the split owns the annotation");
  for (auto annos : mem.getPortAnnotations().getAsRange<ArrayAttr>())
    for (auto anno : annos.getAsRange<DictionaryAttr>())
      if (Annotation(anno).getFieldID())
        return mem.emitError("cannot split a memory with an annotation on a "
                             "field of a port along color lines");

  for (auto port : mem.getResults()) {
    auto portType = type_cast<BundleType>(port.getType());
    for (auto *user : port.getUsers()) {
      auto field = dyn_cast<SubfieldOp>(user);
      if (!field)
        return user->emitError("cannot split the memory '")
               << mem.getName()
               << "' along color lines: this use of its port is neither a "
                  "connect nor an access to one of its fields";
      if (failed(checkUses(field, isControl(portType.getElementName(
                                      field.getFieldIndex())))))
        return failure();
    }
  }

  auto noPortAnnos = builder.getArrayAttr(
      SmallVector<Attribute>(mem.getNumResults(), builder.getArrayAttr({})));
  for (auto [index, color] : llvm::enumerate(colors)) {
    auto partType = type_cast<FIRRTLBaseType>(
        withColor(getColorPartition(dataType, color), color));
    SmallVector<Type> portTypes;
    for (auto port : mem.getPorts())
      portTypes.push_back(
          MemOp::getTypeForPort(mem.getDepth(), partType, port.second));
    bool owns = index == owner;
    auto name = owns || mem.getName().empty()
                    ? mem.getName().str()
                    : (mem.getName() + "_" + getColorSuffix(color)).str();
    parts.push_back(
        MemOp::create(builder, portTypes, mem.getReadLatency(),
                      mem.getWriteLatency(), mem.getDepth(), mem.getRuw(),
                      mem.getPortNames(), name, mem.getNameKind(),
                      owns ? mem.getAnnotations() : builder.getArrayAttr({}),
                      owns ? mem.getPortAnnotations() : noPortAnnos,
                      owns ? mem.getInnerSymAttr() : hw::InnerSymAttr(),
                      MemoryInitAttr(), mem.getPrefixAttr()));
  }

  for (auto [index, port] : llvm::enumerate(mem.getResults())) {
    auto portType = type_cast<BundleType>(port.getType());
    SmallVector<Operation *> users(port.getUsers());
    for (auto *user : llvm::reverse(users)) {
      auto field = cast<SubfieldOp>(user);
      if (isControl(portType.getElementName(field.getFieldIndex()))) {
        rewriteControl(field, index);
        continue;
      }
      SmallVector<unsigned> path = {field.getFieldIndex()};
      rewriteData(field, index, path);
    }
  }
  for (auto *op : toErase)
    op->erase();
  mem.erase();
  return success();
}

namespace {
struct SplitMemoryColorsPass
    : public circt::firrtl::impl::SplitMemoryColorsBase<SplitMemoryColorsPass> {
  void runOnOperation() override {
    SmallVector<MemOp> mixed;
    getOperation().walk([&](MemOp mem) {
      if (mem.getDataType().containsColor() &&
          getPartitionColors(mem.getDataType()).size() > 1)
        mixed.push_back(mem);
    });
    for (auto mem : mixed)
      if (failed(MemorySplit(mem).run()))
        return signalPassFailure();
    if (mixed.empty())
      markAllAnalysesPreserved();
  }
};
} // namespace
