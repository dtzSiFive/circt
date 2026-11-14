//===- LowerColors.cpp - Lower colored hardware to layerblocks ------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines the LowerColors pass, which compiles the declared surface
// of colored hardware into the placement surface the rest of the compiler
// already understands.
//
// A color on a type says "this value exists only in builds where this layer is
// enabled".  A layerblock says the same thing about a region of hardware.  This
// pass rewrites the first into the second: a declaration whose type has colored
// leaves is split along its color partition, the uncolored residue keeps the
// name and the position, and each colored part becomes a color-dropped
// declaration inside the layerblock for its color.
//
//===----------------------------------------------------------------------===//

#include "circt/Dialect/FIRRTL/FIRRTLOps.h"
#include "circt/Dialect/FIRRTL/FIRRTLTypes.h"
#include "circt/Dialect/FIRRTL/FIRRTLUtils.h"
#include "circt/Dialect/FIRRTL/Passes.h"
#include "mlir/IR/Builders.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/TypeSwitch.h"

namespace circt {
namespace firrtl {
#define GEN_PASS_DEF_LOWERCOLORS
#include "circt/Dialect/FIRRTL/Passes.h.inc"
} // namespace firrtl
} // namespace circt

using namespace circt;
using namespace firrtl;

//===----------------------------------------------------------------------===//
// Type projection
//===----------------------------------------------------------------------===//

/// Project `type` onto the leaves whose color is exactly `color`, with the
/// color dropped.  Returns a null type when no leaf of `type` has that color:
/// the partition is empty and there is nothing to declare for it.
///
/// A leaf survives in exactly one partition, so the partitions of a type are
/// disjoint and together cover it.  An aggregate survives in a partition when
/// any of its leaves does, which is what keeps an all-uncolored subtree whole
/// instead of exploding it to leaves the way LowerOpenAggs does.
// NOLINTBEGIN(misc-no-recursion)
static FIRRTLType projectType(FIRRTLType type, SymbolRefAttr color) {
  // A subtree with no colored leaf at all belongs entirely to the uncolored
  // partition.  This is the case that keeps uncolored aggregates whole, and it
  // is also what puts probes and properties, which cannot carry a color, on
  // the uncolored side.
  if (!type.containsColor())
    return color ? FIRRTLType() : type;

  if (auto bundle = type_dyn_cast<BundleType>(type)) {
    SmallVector<BundleType::BundleElement> elements;
    for (auto &element : bundle.getElements()) {
      auto projected = projectType(element.type, color);
      if (!projected)
        continue;
      elements.push_back(
          {element.name, element.isFlip, type_cast<FIRRTLBaseType>(projected)});
    }
    if (elements.empty())
      return {};
    return BundleType::get(type.getContext(), elements, bundle.isConst());
  }

  if (auto vector = type_dyn_cast<FVectorType>(type)) {
    auto projected = projectType(vector.getElementType(), color);
    if (!projected)
      return {};
    return FVectorType::get(type_cast<FIRRTLBaseType>(projected),
                            vector.getNumElements(), vector.isConst());
  }

  if (auto alias = type_dyn_cast<BaseTypeAliasType>(type)) {
    auto projected = projectType(alias.getInnerType(), color);
    if (!projected)
      return {};
    // The alias names the whole type.  It only still names what came back if
    // the partition took everything.
    if (projected == alias.getInnerType())
      return alias;
    return projected;
  }

  // An enum is one value with one tag, so it goes to one partition whole.
  // The caller has refused enums whose variants differ in color.
  if (auto enumType = type_dyn_cast<FEnumType>(type)) {
    if (getFloorColor(enumType) != color)
      return {};
    return enumType.getAllColorDroppedType();
  }

  // A leaf.
  auto base = type_cast<FIRRTLBaseType>(type);
  if (base.getColor() != color)
    return {};
  return base.getAllColorDroppedType();
}
// NOLINTEND(misc-no-recursion)

/// Whether `type` contains an enum whose variants differ in color.  Such an
/// enum cannot be split: its parts would need a tag each.
// NOLINTBEGIN(misc-no-recursion)
static bool hasMixedColorEnum(FIRRTLType type) {
  if (!type.containsColor())
    return false;
  if (auto bundle = type_dyn_cast<BundleType>(type))
    return llvm::any_of(
        bundle, [](auto element) { return hasMixedColorEnum(element.type); });
  if (auto vector = type_dyn_cast<FVectorType>(type))
    return hasMixedColorEnum(vector.getElementType());
  if (auto alias = type_dyn_cast<BaseTypeAliasType>(type))
    return hasMixedColorEnum(alias.getInnerType());
  if (auto enumType = type_dyn_cast<FEnumType>(type))
    return getCeilColor(enumType) != getFloorColor(enumType);
  return false;
}
// NOLINTEND(misc-no-recursion)

/// Collect the distinct leaf colors of `type`, uncolored first and then in
/// symbol order, so the partitions of a declaration are visited
/// deterministically.
// NOLINTBEGIN(misc-no-recursion)
static void collectLeafColors(FIRRTLType type, SetVector<Attribute> &colors) {
  if (auto bundle = type_dyn_cast<BundleType>(type)) {
    for (auto &element : bundle.getElements())
      collectLeafColors(element.type, colors);
    return;
  }
  if (auto vector = type_dyn_cast<FVectorType>(type)) {
    if (vector.getNumElements() != 0)
      collectLeafColors(vector.getElementType(), colors);
    return;
  }
  if (auto alias = type_dyn_cast<BaseTypeAliasType>(type)) {
    collectLeafColors(alias.getInnerType(), colors);
    return;
  }
  if (auto enumType = type_dyn_cast<FEnumType>(type)) {
    if (isLeaflessEnum(enumType)) {
      colors.insert(SymbolRefAttr());
      return;
    }
    for (auto &element : enumType.getElements())
      collectLeafColors(element.type, colors);
    return;
  }
  colors.insert(getColor(type));
}
// NOLINTEND(misc-no-recursion)

/// The colors of the partitions of `type`, in a deterministic order: the
/// uncolored partition first, then colored partitions by symbol order.
static SmallVector<SymbolRefAttr> partitionColors(FIRRTLType type) {
  SetVector<Attribute> colors;
  collectLeafColors(type, colors);
  SmallVector<SymbolRefAttr> result;
  for (auto color : colors)
    result.push_back(cast_or_null<SymbolRefAttr>(color));
  llvm::sort(result, [](SymbolRefAttr lhs, SymbolRefAttr rhs) {
    if (!lhs)
      return (bool)rhs;
    if (!rhs)
      return false;
    std::string lhsStr, rhsStr;
    llvm::raw_string_ostream(lhsStr) << lhs;
    llvm::raw_string_ostream(rhsStr) << rhs;
    return lhsStr < rhsStr;
  });
  return result;
}

/// The index element `index` of `bundle` has in the projection of `bundle` onto
/// `color`, or nullopt when that element does not appear in the partition.
static std::optional<unsigned> projectedIndex(BundleType bundle, unsigned index,
                                              SymbolRefAttr color) {
  unsigned projected = 0;
  for (auto [i, element] : llvm::enumerate(bundle.getElements())) {
    if (!projectType(element.type, color))
      continue;
    if (i == index)
      return projected;
    ++projected;
  }
  return std::nullopt;
}

/// A short, legal identifier fragment for a color: `@DV::@Trace` becomes
/// `DV_Trace`.  This is what turns a declaration name into its per-color
/// sibling's name.
static std::string colorSuffix(SymbolRefAttr color) {
  std::string result = color.getRootReference().str();
  for (auto nested : color.getNestedReferences())
    result += "_" + nested.getValue().str();
  return result;
}

//===----------------------------------------------------------------------===//
// The pass
//===----------------------------------------------------------------------===//

namespace {

/// The values a single original value was split into, one per partition.  A
/// value that is not split has no entry; a value that is split has no uses left
/// once the module has been rewritten.
using PartMap = SmallVector<std::pair<SymbolRefAttr, Value>, 2>;

/// The per-module rewrite.  It holds builders, which are not copyable, so it
/// lives beside the pass rather than inside it.
struct ColorSplitter {
  ColorSplitter(FModuleOp module) : module(module) {}

  /// Split the module along its color lines.  Returns failure when the module
  /// uses a construct this pass does not lower.
  LogicalResult run();

private:
  /// Reject a construct this pass does not lower.  Every rejection names the
  /// construct, because a silently mislowered color is hardware that survives
  /// into a build where the user said it does not exist.
  InFlightDiagnostic reject(Operation *op) {
    rejected = true;
    return op->emitError();
  }

  /// The insertion builder for a color, creating the layerblock chain for it on
  /// first use.  Every builder inserts at the front of its block and advances,
  /// so a color's own operations always precede the nested layerblocks that
  /// were created inside it.
  OpBuilder &builderFor(SymbolRefAttr color);

  /// The builder for the layerblock of exactly `color`, without the floor.
  OpBuilder &blockBuilder(SymbolRefAttr color);

  /// Rewrite one operation of the module body or of an adopted layerblock.
  void processOp(Operation &op);

  /// Move the contents of a layerblock the user wrote into this pass's block
  /// for the same layer, rewriting them on the way.
  void adoptLayerBlock(LayerBlockOp layerBlock);

  /// The value `root` takes at `path` within partition `color`, materializing
  /// the subfield and subindex chain in that partition's block.  The path is
  /// indexed against the type `root` had before the split.
  Value accessPath(Value root, ArrayRef<unsigned> path, SymbolRefAttr color);

  /// The partition map of `value`: its split parts if it was split, and
  /// otherwise the identity map on the uncolored partition.
  PartMap partsOf(Value value);

  /// The part of `value` living in partition `color`, or a null value when the
  /// partition is empty.
  Value partOf(Value value, SymbolRefAttr color);

  /// The value to use in place of `value`, which must be whole within one
  /// color: its one part if it was split, and otherwise itself.
  Value resolve(Value value);

  void splitDecl(Operation *op, Value result, FIRRTLType type, StringRef name);
  void splitConnect(FConnectLike connect);
  void emitSplitConnect(FConnectLike connect, Value dest, FIRRTLType destType,
                        Value src, FIRRTLType srcType,
                        SmallVectorImpl<unsigned> &path, bool flipped);
  void splitSubfield(SubfieldOp op);
  void splitSubindex(SubindexOp op);
  void splitInvalid(InvalidValueOp op);
  void moveExpr(Operation *op);
  void moveStatement(Operation *op);
  void lowerSocket(SocketOp socket);
  void lowerMemory(MemOp mem);

  MLIRContext *getContext() { return module.getContext(); }

  bool rejected = false;
  FModuleOp module;
  /// The layer of the layerblock being adopted, or null at the top of the
  /// module.  Everything inside a layerblock is at least this colored, so
  /// every partition of what is inside it lands at or below this layer's
  /// block.
  SymbolRefAttr floor;
  /// The builder for the uncolored partition, positioned at the operation being
  /// rewritten.
  std::unique_ptr<OpBuilder> uncoloredBuilder;
  DenseMap<Attribute, std::unique_ptr<OpBuilder>> colorBuilders;
  /// The layerblocks this pass created, which the walk must not adopt.
  DenseSet<Operation *> ownBlocks;
  DenseMap<Value, PartMap> splitValues;
  /// Expression results this pass moved into a layerblock whole, with the
  /// color they had.  Their types no longer say so.
  DenseMap<Value, SymbolRefAttr> movedValues;
  /// Memoizes one step of an access chain so a leafwise connect does not build
  /// a fresh subfield for every leaf under a shared prefix.
  DenseMap<std::pair<Value, unsigned>, Value> accessCache;
  SmallVector<Operation *> toErase;
};

struct LowerColorsPass
    : public circt::firrtl::impl::LowerColorsBase<LowerColorsPass> {
  void runOnOperation() override {
    if (failed(ColorSplitter(getOperation()).run()))
      signalPassFailure();
  }
};

} // namespace

OpBuilder &ColorSplitter::builderFor(SymbolRefAttr color) {
  // The verifier has checked that a color inside a layerblock has a join with
  // the layerblock's layer.
  return blockBuilder(joinColors(color, floor).value_or(floor));
}

OpBuilder &ColorSplitter::blockBuilder(SymbolRefAttr color) {
  if (!color)
    return *uncoloredBuilder;
  if (auto it = colorBuilders.find(color); it != colorBuilders.end())
    return *it->second;

  // A nested layerblock must sit inside its parent's, so the chain is created
  // outermost first and each link is placed in the link above it.  The parent
  // is built before this color takes a slot in the map, because taking one can
  // rehash it.
  SymbolRefAttr parentColor;
  if (!color.getNestedReferences().empty())
    parentColor = SymbolRefAttr::get(color.getRootReference(),
                                     color.getNestedReferences().drop_back());
  OpBuilder &parent = blockBuilder(parentColor);

  // A layerblock captures values from around it, so it goes at the end of its
  // parent's block where everything already declared dominates it.
  OpBuilder placer(parent.getContext());
  placer.setInsertionPointToEnd(parent.getInsertionBlock());
  auto layerBlock = LayerBlockOp::create(placer, module.getLoc(), color);
  layerBlock.getRegion().emplaceBlock();
  ownBlocks.insert(layerBlock);
  // The parent keeps inserting ahead of the blocks nested in it, so a value a
  // nested block captures is always defined before the block that captures it.
  if (parent.getInsertionPoint() == parent.getInsertionBlock()->end())
    parent.setInsertionPoint(layerBlock);

  auto builder = std::make_unique<OpBuilder>(getContext());
  builder->setInsertionPointToStart(&layerBlock.getRegion().front());
  auto &slot = colorBuilders[color];
  slot = std::move(builder);
  return *slot;
}

PartMap ColorSplitter::partsOf(Value value) {
  auto it = splitValues.find(value);
  if (it != splitValues.end())
    return it->second;
  return {{SymbolRefAttr(), value}};
}

Value ColorSplitter::resolve(Value value) {
  auto parts = partsOf(value);
  return parts.size() == 1 ? parts.front().second : value;
}

Value ColorSplitter::partOf(Value value, SymbolRefAttr color) {
  // A moved expression is whole and already where its color put it.
  if (movedValues.count(value))
    return value;
  for (auto [partColor, partValue] : partsOf(value))
    if (partColor == color)
      return partValue;
  return {};
}

Value ColorSplitter::accessPath(Value root, ArrayRef<unsigned> path,
                                SymbolRefAttr color) {
  Value value = partOf(root, color);
  if (!value)
    return {};
  auto moved = movedValues.find(root);
  auto &builder =
      builderFor(moved != movedValues.end() ? moved->second : color);
  auto type = type_cast<FIRRTLType>(root.getType());
  for (unsigned index : path) {
    if (auto bundle = type_dyn_cast<BundleType>(type)) {
      auto projected = projectedIndex(bundle, index, color);
      assert(projected && "the partition was chosen to contain this element");
      auto key = std::make_pair(value, *projected);
      auto it = accessCache.find(key);
      if (it != accessCache.end()) {
        value = it->second;
      } else {
        value = SubfieldOp::create(builder, value.getLoc(), value, *projected);
        accessCache[key] = value;
      }
      type = bundle.getElementType(index);
      continue;
    }
    auto vector = type_cast<FVectorType>(type);
    auto key = std::make_pair(value, index);
    auto it = accessCache.find(key);
    if (it != accessCache.end()) {
      value = it->second;
    } else {
      value = SubindexOp::create(builder, value.getLoc(), value, index);
      accessCache[key] = value;
    }
    type = vector.getElementType();
  }
  return value;
}

void ColorSplitter::splitDecl(Operation *op, Value result, FIRRTLType type,
                              StringRef name) {
  auto colors = partitionColors(type);

  // A register exists only where its clock and reset exist, so its color is at
  // least the join of theirs.  That join is a requirement on the DECLARATION,
  // not a rewrite: the register's readers already have colors of their own, and
  // moving the register into a layerblock they are not in would leave them
  // reading hardware that a disabled build deletes.
  if (isa<RegOp, RegResetOp>(op)) {
    SymbolRefAttr driven;
    for (auto operand : op->getOperands().take_front(isa<RegOp>(op) ? 1 : 2)) {
      auto color = getFloorColor(type_cast<FIRRTLType>(operand.getType()));
      auto joined = joinColors(driven, color);
      if (!joined) {
        reject(op) << "the clock and reset of this register have sibling "
                      "colors, which have no join in the layer hierarchy";
        return;
      }
      driven = *joined;
    }
    if (driven && !isColorAtMost(driven, floor) &&
        !isColorAtMost(driven, getFloorColor(type))) {
      reject(op) << "a register clocked or reset by a value colored '" << driven
                 << "' must be declared at least as colored";
      return;
    }
  }

  // An inner symbol or an annotation names the declaration as a whole.  A split
  // has no single declaration for it to keep naming, and picking one silently
  // moves whatever the symbol targets into or out of a layer.
  if (colors.size() > 1) {
    if (auto symOp = dyn_cast<hw::InnerSymbolOpInterface>(op))
      if (symOp.getInnerSymAttr()) {
        reject(op) << "cannot split a declaration with an inner symbol along "
                      "color lines: no part of the split owns the symbol";
        return;
      }
    if (auto annos = op->getAttrOfType<ArrayAttr>("annotations"))
      if (!annos.empty()) {
        reject(op) << "cannot split an annotated declaration along color "
                      "lines: no part of the split owns the annotation";
        return;
      }
  }

  PartMap parts;
  for (auto color : colors) {
    auto partType = projectType(type, color);
    assert(partType && "a partition color came from a leaf of this type");
    auto &builder = builderFor(color);
    std::string partName = color && !name.empty()
                               ? (name + "_" + colorSuffix(color)).str()
                               : name.str();

    Value part =
        TypeSwitch<Operation *, Value>(op)
            .Case<WireOp>([&](WireOp wire) -> Value {
              return WireOp::create(builder, wire.getLoc(), partType, partName,
                                    wire.getNameKind(),
                                    builder.getArrayAttr({}), StringAttr(),
                                    /*forceable=*/false, wire.getDomains())
                  .getResult();
            })
            .Case<NodeOp>([&](NodeOp node) -> Value {
              auto input = partOf(node.getInput(), color);
              if (!input) {
                reject(op) << "the input of a colored node must be split the "
                              "same way the node is";
                return {};
              }
              return NodeOp::create(builder, node.getLoc(), input, partName,
                                    node.getNameKind())
                  .getResult();
            })
            .Case<RegOp>([&](RegOp reg) -> Value {
              return RegOp::create(builder, reg.getLoc(), partType,
                                   resolve(reg.getClockVal()), partName,
                                   reg.getNameKind())
                  .getResult();
            })
            .Case<RegResetOp>([&](RegResetOp reg) -> Value {
              Value resetValue = partOf(reg.getResetValue(), color);
              if (resetValue && resetValue.getType() != partType)
                resetValue = {};
              // A reset value less colored than the register is whole, in a
              // block around this one.
              auto whole = resolve(reg.getResetValue());
              if (!resetValue && type_cast<FIRRTLBaseType>(whole.getType())
                                         .getAllColorDroppedType() == partType)
                resetValue = whole;
              if (!resetValue) {
                reject(op) << "the reset value of a partially colored register "
                              "must be colored the same way the register is";
                return {};
              }
              return RegResetOp::create(builder, reg.getLoc(), partType,
                                        resolve(reg.getClockVal()),
                                        resolve(reg.getResetSignal()),
                                        resetValue, partName, reg.getNameKind())
                  .getResult();
            })
            .Default([&](Operation *) -> Value {
              reject(op) << "declaration with a layer color is not lowered by "
                            "this pass";
              return {};
            });
    if (!part)
      return;
    parts.push_back({color, part});
  }

  // A declaration that lands whole in one partition is still one declaration,
  // so it keeps its inner symbol, its annotations and its initial value.
  if (parts.size() == 1) {
    auto *partOp = parts.front().second.getDefiningOp();
    if (auto symOp = dyn_cast<hw::InnerSymbolOpInterface>(op))
      if (auto sym = symOp.getInnerSymAttr())
        cast<hw::InnerSymbolOpInterface>(partOp).setInnerSymbolAttr(sym);
    for (StringRef name : {"annotations", "initial"})
      if (auto attr = op->getAttr(name))
        partOp->setAttr(name, attr);
  }

  splitValues[result] = parts;
  toErase.push_back(op);
}

void ColorSplitter::emitSplitConnect(FConnectLike connect, Value dest,
                                     FIRRTLType destType, Value src,
                                     FIRRTLType srcType,
                                     SmallVectorImpl<unsigned> &path,
                                     bool flipped) {
  auto destColors = partitionColors(flipped ? srcType : destType);
  auto srcColors = partitionColors(flipped ? destType : srcType);

  // Where both sides sit whole inside one partition, the connect stays whole.
  // The source's color is at most the destination's by the gain-only law, so
  // the source's block encloses the destination's and the value is in scope.
  if (destColors.size() == 1 && srcColors.size() == 1) {
    auto destColor = destColors.front();
    auto destValue = accessPath(flipped ? src : dest, path, destColor);
    auto srcValue = accessPath(flipped ? dest : src, path, srcColors.front());
    assert(destValue && srcValue && "a partition of a type it came from");
    auto &builder = builderFor(destColor);
    if (isa<MatchingConnectOp>(connect.getOperation()))
      MatchingConnectOp::create(builder, connect.getLoc(), destValue, srcValue);
    else
      ConnectOp::create(builder, connect.getLoc(), destValue, srcValue);
    return;
  }

  // The two sides disagree about where the boundary is, so descend to where
  // they agree.  A flipped field flows the other way, so the roles swap.
  if (auto bundle = type_dyn_cast<BundleType>(destType)) {
    auto srcBundle = type_cast<BundleType>(srcType);
    for (auto [index, element] : llvm::enumerate(bundle.getElements())) {
      path.push_back(index);
      emitSplitConnect(connect, dest, element.type, src,
                       srcBundle.getElementType(index), path,
                       flipped ^ element.isFlip);
      path.pop_back();
    }
    return;
  }
  if (auto vector = type_dyn_cast<FVectorType>(destType)) {
    auto srcVector = type_cast<FVectorType>(srcType);
    for (unsigned index = 0, end = vector.getNumElements(); index != end;
         ++index) {
      path.push_back(index);
      emitSplitConnect(connect, dest, vector.getElementType(), src,
                       srcVector.getElementType(), path, flipped);
      path.pop_back();
    }
    return;
  }
  if (auto alias = type_dyn_cast<BaseTypeAliasType>(destType)) {
    emitSplitConnect(connect, dest, alias.getInnerType(), src, srcType, path,
                     flipped);
    return;
  }
  if (auto alias = type_dyn_cast<BaseTypeAliasType>(srcType)) {
    emitSplitConnect(connect, dest, destType, src, alias.getInnerType(), path,
                     flipped);
    return;
  }

  reject(connect) << "cannot split a connect of this type along color lines";
}

void ColorSplitter::splitConnect(FConnectLike connect) {
  auto dest = connect.getDest();
  auto src = connect.getSrc();
  // A moved expression has had its color dropped from its type; the connect
  // is split by the color it had.
  auto typeOf = [&](Value value) {
    auto type = type_cast<FIRRTLType>(value.getType());
    if (auto moved = movedValues.find(value); moved != movedValues.end())
      type = withColor(type, moved->second);
    return type;
  };
  auto destType = typeOf(dest);
  auto srcType = typeOf(src);
  SmallVector<unsigned> path;
  emitSplitConnect(connect, dest, destType, src, srcType, path,
                   /*flipped=*/false);
  toErase.push_back(connect);
}

void ColorSplitter::splitSubfield(SubfieldOp op) {
  auto bundle = op.getInput().getType();
  auto index = op.getFieldIndex();
  PartMap parts;
  for (auto [color, value] : partsOf(op.getInput())) {
    auto projected = projectedIndex(bundle, index, color);
    if (!projected)
      continue;
    auto &builder = builderFor(color);
    parts.push_back(
        {color, SubfieldOp::create(builder, op.getLoc(), value, *projected)});
  }
  splitValues[op.getResult()] = parts;
  // A field that landed entirely in the uncolored partition has the type it
  // always had, so anything downstream can keep using it unchanged.
  if (parts.size() == 1 && !parts.front().first)
    op.getResult().replaceAllUsesWith(parts.front().second);
  toErase.push_back(op);
}

void ColorSplitter::splitSubindex(SubindexOp op) {
  auto index = op.getIndex();
  PartMap parts;
  for (auto [color, value] : partsOf(op.getInput())) {
    auto &builder = builderFor(color);
    parts.push_back(
        {color, SubindexOp::create(builder, op.getLoc(), value, index)});
  }
  splitValues[op.getResult()] = parts;
  if (parts.size() == 1 && !parts.front().first)
    op.getResult().replaceAllUsesWith(parts.front().second);
  toErase.push_back(op);
}

void ColorSplitter::splitInvalid(InvalidValueOp op) {
  auto type = type_cast<FIRRTLType>(op.getType());
  PartMap parts;
  for (auto color : partitionColors(type)) {
    auto partType = projectType(type, color);
    auto &builder = builderFor(color);
    parts.push_back(
        {color, InvalidValueOp::create(builder, op.getLoc(), partType)});
  }
  splitValues[op.getResult()] = parts;
  toErase.push_back(op);
}

void ColorSplitter::moveExpr(Operation *op) {
  auto type = type_cast<FIRRTLType>(op->getResult(0).getType());
  if (!type_isa<FIRRTLBaseType>(type)) {
    reject(op) << "a probe of colored hardware is not lowered by this pass";
    return;
  }
  auto colors = partitionColors(type);
  if (colors.size() != 1) {
    reject(op) << "cannot split the result of an expression along color lines";
    return;
  }
  auto color = colors.front();
  for (auto &operand : op->getOpOperands()) {
    if (!splitValues.count(operand.get()))
      continue;
    // A split operand of an expression is a whole value, not a partition of
    // one: the join rule gave the result one color, so each operand has one.
    auto operandColors =
        partitionColors(type_cast<FIRRTLType>(operand.get().getType()));
    if (operandColors.size() != 1) {
      reject(op) << "an operand of this expression is split across colors";
      return;
    }
    operand.set(partOf(operand.get(), operandColors.front()));
  }
  auto &builder = builderFor(color);
  op->moveBefore(builder.getInsertionBlock(), builder.getInsertionPoint());
  op->getResult(0).setType(
      type_cast<FIRRTLBaseType>(type).getAllColorDroppedType());
  if (color)
    movedValues[op->getResult(0)] = color;
}

void ColorSplitter::moveStatement(Operation *op) {
  // A statement that reads colored data only happens where that data exists, so
  // it moves to the join of the colors it reads.
  SymbolRefAttr color;
  for (auto operand : op->getOperands()) {
    SymbolRefAttr operandColor;
    if (auto moved = movedValues.find(operand); moved != movedValues.end()) {
      operandColor = moved->second;
    } else {
      auto type = type_dyn_cast<FIRRTLType>(operand.getType());
      if (!type || !type.containsColor())
        continue;
      auto operandColors = partitionColors(type);
      if (operandColors.size() != 1) {
        reject(op) << "an operand of this statement is split across colors";
        return;
      }
      operandColor = operandColors.front();
    }
    auto joined = joinColors(color, operandColor);
    if (!joined) {
      reject(op) << "this statement reads values with sibling colors, which "
                    "have no join in the layer hierarchy";
      return;
    }
    color = *joined;
  }
  for (auto &operand : op->getOpOperands()) {
    if (!splitValues.count(operand.get()))
      continue;
    auto operandColors =
        partitionColors(type_cast<FIRRTLType>(operand.get().getType()));
    operand.set(partOf(operand.get(), operandColors.front()));
  }
  auto &builder = builderFor(color);
  op->moveBefore(builder.getInsertionBlock(), builder.getInsertionPoint());
}

void ColorSplitter::lowerSocket(SocketOp socket) {
  // A socket stays where it is declared.  Its capability's type keeps the
  // color, which is what the socket lowering reads, so drives and delegates
  // are untouched.  Only the data is hardware of the socket's color: it drops
  // the color, and its readers go to the block of that color, exactly as the
  // readers of an expression moved whole do.
  auto data = socket.getData();
  auto color = data.getType().getColor();
  assert(color && "only a socket with colored data reaches here");
  data.setType(data.getType().getAllColorDroppedType());
  movedValues[data] = color;
}

void ColorSplitter::lowerMemory(MemOp mem) {
  // A memory whose data is all of one color exists only where that color
  // does, and so do its ports, so it moves whole into the block of the color,
  // as a register does.  It keeps its name: a memory is lowered to modules
  // named after it, and this one has to lower the way the same memory written
  // in that block does.
  auto dataType = mem.getDataType();
  auto color = getFloorColor(dataType);
  if (getCeilColor(dataType) != color) {
    reject(mem) << "a memory whose data has more than one layer color is not "
                   "lowered by this pass";
    return;
  }
  SmallVector<Type> portTypes;
  for (auto port : mem.getResults())
    portTypes.push_back(
        type_cast<FIRRTLBaseType>(port.getType()).getAllColorDroppedType());
  auto part = MemOp::create(
      builderFor(color), mem.getLoc(), portTypes, mem.getReadLatency(),
      mem.getWriteLatency(), mem.getDepth(), mem.getRuw(), mem.getPortNames(),
      mem.getName(), mem.getNameKind(), mem.getAnnotations(),
      mem.getPortAnnotations(), mem.getInnerSymAttr(), mem.getInitAttr(),
      mem.getPrefixAttr());
  for (auto [port, partPort] : llvm::zip(mem.getResults(), part.getResults()))
    splitValues[port] = {{color, partPort}};
  toErase.push_back(mem);
}

void ColorSplitter::adoptLayerBlock(LayerBlockOp layerBlock) {
  // A layerblock colors what is declared in it, so its contents belong in the
  // one block this pass keeps per layer, next to the parts of declarations
  // colored by type.  Nothing outside a layerblock can use a value defined in
  // it, so its contents may move later in the module.
  auto outer = floor;
  floor = layerBlock.getLayerName();
  for (auto &op : llvm::make_early_inc_range(*layerBlock.getBody())) {
    auto &builder = builderFor({});
    op.moveBefore(builder.getInsertionBlock(), builder.getInsertionPoint());
    processOp(op);
    if (rejected)
      break;
  }
  floor = outer;
  // An access made in here is not in scope outside.
  accessCache.clear();
  if (!rejected)
    layerBlock.erase();
}

void ColorSplitter::processOp(Operation &op) {

  bool colorInResults = llvm::any_of(op.getResults(), [](Value value) {
    return containsColor(value.getType());
  });
  bool splitOperand = llvm::any_of(op.getOperands(), [&](Value value) {
    return splitValues.count(value) || movedValues.count(value);
  });

  // The verifier checks this, but a color with no join with the layerblock
  // around it has no block to go to.
  if (floor && colorInResults &&
      llvm::any_of(op.getResults(), [&](Value value) {
        auto type = type_dyn_cast<FIRRTLType>(value.getType());
        if (!type || !type.containsColor())
          return false;
        auto ceil = getCeilColor(type);
        return !ceil || !joinColors(*ceil, floor);
      })) {
    reject(&op) << "colored hardware in a layerblock of a sibling layer has no "
                   "layerblock to be lowered into";
    return;
  }

  if (auto layerBlock = dyn_cast<LayerBlockOp>(op)) {
    if (!ownBlocks.count(&op))
      adoptLayerBlock(layerBlock);
    return;
  }

  // Constructs this pass refuses rather than guesses at.
  if (isa<WhenOp, MatchOp>(op)) {
    bool inner = false;
    op.walk([&](Operation *nested) {
      for (auto result : nested->getResults())
        if (containsColor(result.getType()))
          inner = true;
    });
    if (inner || splitOperand)
      reject(&op) << "colored hardware inside a 'when' or 'match' is not "
                     "lowered by this pass; run it after ExpandWhens";
    return;
  }
  if (auto mem = dyn_cast<MemOp>(op)) {
    if (colorInResults)
      lowerMemory(mem);
    return;
  }
  if (isa<InstanceOp, InstanceChoiceOp>(op)) {
    if (colorInResults || splitOperand)
      reject(&op) << "an instance port has a layer color, which is not "
                     "supported on an extmodule, or on a port with a symbol, "
                     "an annotation, analog or const data, or a colored leaf "
                     "that is not ground";
    return;
  }
  if (auto subaccess = dyn_cast<SubaccessOp>(op)) {
    if (partsOf(subaccess.getInput()).size() > 1) {
      reject(&op) << "cannot subaccess a vector whose element type is split "
                     "along color lines: the element parts live in different "
                     "layerblocks";
      return;
    }
  }

  if (!colorInResults && !splitOperand)
    return;

  // A probe's type names its own layer, so reading colored hardware into one
  // gives a result whose type shows no color to drop.  Moving it would need
  // its layer restated, which is the probe leg of colored ports.
  if (splitOperand && llvm::any_of(op.getResultTypes(), [](Type type) {
        return type_isa<RefType>(type);
      })) {
    reject(&op) << "a probe of colored hardware is not lowered by this pass";
    return;
  }

  if (isa<ContractOp>(op)) {
    reject(&op) << "a contract over colored hardware is not lowered by this "
                   "pass";
    return;
  }

  // A field or element of an expression that was moved whole goes where the
  // expression went.
  if (isa<SubfieldOp, SubindexOp>(op) && movedValues.count(op.getOperand(0))) {
    moveExpr(&op);
    return;
  }

  if (llvm::any_of(op.getResults(), [](Value value) {
        auto type = type_dyn_cast<FIRRTLType>(value.getType());
        return type && hasMixedColorEnum(type);
      })) {
    reject(&op) << "an enum whose variants differ in layer color cannot be "
                   "split along color lines";
    return;
  }

  TypeSwitch<Operation *>(&op)
      .Case<WireOp, RegOp>([&](auto decl) {
        if (decl.getForceable()) {
          reject(&op) << "cannot split a forceable declaration along color "
                         "lines";
          return;
        }
        splitDecl(&op, decl.getResult(),
                  type_cast<FIRRTLType>(decl.getResult().getType()),
                  decl.getName());
      })
      .Case<NodeOp, RegResetOp>([&](auto decl) {
        if (decl.getForceable()) {
          reject(&op) << "cannot split a forceable declaration along color "
                         "lines";
          return;
        }
        splitDecl(&op, decl.getResult(),
                  type_cast<FIRRTLType>(decl.getResult().getType()),
                  decl.getName());
      })
      .Case<SocketOp>([&](SocketOp socket) { lowerSocket(socket); })
      .Case<SubfieldOp>([&](SubfieldOp sub) { splitSubfield(sub); })
      .Case<SubindexOp>([&](SubindexOp sub) { splitSubindex(sub); })
      .Case<InvalidValueOp>([&](InvalidValueOp inv) { splitInvalid(inv); })
      .Case<ConnectOp, MatchingConnectOp>(
          [&](auto connect) { splitConnect(connect); })
      .Default([&](Operation *op) {
        if (op->getNumResults() == 1 && colorInResults) {
          moveExpr(op);
          return;
        }
        if (op->getNumResults() == 0) {
          moveStatement(op);
          return;
        }
        // An uncolored result stays where it is and reads the parts of what
        // it read, provided each is whole and in a block around this one.
        if (!colorInResults &&
            llvm::all_of(op->getOperands(), [&](Value value) {
              if (!splitValues.count(value))
                return true;
              auto parts = partsOf(value);
              return parts.size() == 1 &&
                     isColorAtMost(parts.front().first, floor);
            })) {
          for (auto &operand : op->getOpOperands())
            operand.set(resolve(operand.get()));
          return;
        }
        reject(op) << "operation uses colored hardware and is not lowered by "
                      "this pass";
      });
}

LogicalResult ColorSplitter::run() {
  // A port color is a signature change, and every instantiation site has to
  // agree on it.  LowerColoredPorts makes that change before this pass; a
  // colored port left here is one it does not lower.
  for (auto &port : module.getPorts()) {
    if (!containsColor(port.type))
      continue;
    module.emitError() << "port '" << port.getName()
                       << "' has a layer color, which is not supported on a "
                          "port with a symbol, an annotation, analog or const "
                          "data, or a colored leaf that is not ground";
    return failure();
  }

  bool anyColor = false;
  module.walk([&](Operation *op) {
    for (auto result : op->getResults())
      if (containsColor(result.getType()))
        anyColor = true;
  });
  if (!anyColor)
    return success();

  // An rwprobe names its target by symbol rather than reading it, so the
  // rewrite would move a colored target away from it unseen.
  SmallVector<RWProbeOp> rwprobes;
  module.walk([&](RWProbeOp rwprobe) { rwprobes.push_back(rwprobe); });
  if (!rwprobes.empty()) {
    hw::InnerSymbolTable symbols(module);
    for (auto rwprobe : rwprobes) {
      auto target =
          getFieldRefForTarget(symbols.lookup(rwprobe.getTarget().getName()));
      if (!target || !containsColor(hw::FieldIdImpl::getFinalTypeByFieldID(
                         target.getValue().getType(), target.getFieldID())))
        continue;
      reject(rwprobe) << "a probe of colored hardware is not lowered by this "
                         "pass";
      return failure();
    }
  }

  uncoloredBuilder = std::make_unique<OpBuilder>(getContext());

  for (auto &op : llvm::make_early_inc_range(*module.getBodyBlock())) {
    uncoloredBuilder->setInsertionPoint(&op);
    processOp(op);
    // A rejection leaves values half rewritten; nothing after it can be
    // trusted to find what it expects.
    if (rejected)
      return failure();
  }

  // A rejection already said what is wrong.  Anything the partial rewrite left
  // behind would only produce follow-on noise, so stop here.
  if (rejected)
    return failure();

  for (auto *op : llvm::reverse(toErase)) {
    // A split value with uses left means something read it that the pass did
    // not rewrite.  Erasing under it would be a crash, and leaving it would be
    // a color that survives; say so instead.
    if (!op->use_empty()) {
      reject(op) << "a value split along color lines is still used by an "
                    "operation this pass does not lower";
      continue;
    }
    op->dropAllReferences();
    op->erase();
  }

  // Nothing may still be colored: a color that reaches SpecializeLayers is a
  // symbol reference to a layer that pass is free to rename or delete.
  auto result = module.walk([&](Operation *op) {
    for (auto value : op->getResults())
      if (containsColor(value.getType())) {
        op->emitError() << "layer color survived LowerColors";
        return WalkResult::interrupt();
      }
    return WalkResult::advance();
  });
  if (result.wasInterrupted())
    return failure();
  return success();
}
