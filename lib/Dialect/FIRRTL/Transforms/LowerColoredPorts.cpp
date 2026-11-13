//===- LowerColoredPorts.cpp - Colored ports as probes and sockets --------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// EXPERIMENTAL.  This pass realizes a colored port with the capability tier,
// which already lowers in every layer convention, so that LowerColors never
// sees one:
//
//   - A colored output becomes an output probe of that color.  The child
//     defines it from a color-dropped wire in a layerblock of the color; the
//     parent reads it with `ref.resolve` in a layerblock of the color.
//   - A colored input becomes an output socket of that color.  The child
//     declares the socket in a layerblock of the color and hands its
//     capability up; the parent drives it in a layerblock of the color.
//
// Inside each module the old port is replaced by a colored proxy wire, and at
// each instance the old result is replaced by one, so the colored hardware
// around them is untouched and LowerColors lowers it as before.  Everything
// downstream is existing machinery: SpecializeLayers and LowerXMR realize
// the probe and the socket as real ports, as bind collateral, or as inline
// code, per configuration.
//
// The rewrite of a module's signature is a pure function of its old
// signature, so each instance replays it from its own result types without
// coordination, and modules are processed in parallel.
//
// A public module's colored port is realized the same way, so its signature
// follows the layer configuration: bound, it is a probe or socket port with
// the reference ABI; with the color enabled, an ordinary port, because the
// enabled color is specialized away before this pass; with it disabled, no
// port at all.
//
// An aggregate port is realized leaf by leaf.  Its uncolored leaves stay in
// the port, under its name, and each colored ground leaf becomes a capability
// port of its own, named by its path and pointing the way the leaf flows.
//
// A ground colored port the body only connects to an instance's colored port
// of the same type is a pass-through: the module hands up the instance's
// capability, or defines its probe from the instance's, and makes no target
// or source of its own.
//
// A port with a symbol or an annotation, or whose colored leaves are not all
// ground, or that holds analog or const data, is left alone, and LowerColors
// refuses it as before.  Instance choices are left alone too, so a module with
// a realized port must not be an alternative of one; that is refused here.
//
//===----------------------------------------------------------------------===//

#include "circt/Dialect/FIRRTL/FIRRTLInstanceGraph.h"
#include "circt/Dialect/FIRRTL/FIRRTLOps.h"
#include "circt/Dialect/FIRRTL/FIRRTLTypes.h"
#include "circt/Dialect/FIRRTL/FIRRTLUtils.h"
#include "circt/Dialect/FIRRTL/LayerSet.h"
#include "circt/Dialect/FIRRTL/Passes.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "mlir/IR/Threading.h"

namespace circt {
namespace firrtl {
#define GEN_PASS_DEF_LOWERCOLOREDPORTS
#include "circt/Dialect/FIRRTL/Passes.h.inc"
} // namespace firrtl
} // namespace circt

using namespace circt;
using namespace firrtl;

namespace {
/// A colored ground leaf of a port, realized as a capability port of its own.
struct LeafPlan {
  /// The field and element indices from the port's type to the leaf.
  SmallVector<unsigned> path;
  /// The capability port's name.
  std::string name;
  SymbolRefAttr color;
  FIRRTLBaseType dataType;
  /// Whether the leaf flows into the module.
  bool isInput = false;
};

/// An uncolored leaf of a port that also has colored ones.  It stays in the
/// port, whose type keeps only the uncolored leaves.
struct ResidueLeaf {
  SmallVector<unsigned> path;
  SmallVector<unsigned> residuePath;
  bool isInput = false;
};

/// How one port is realized.  Null when the port is left alone.  The port's
/// slot keeps the residue when there is one, and the first capability
/// otherwise; the other capabilities are inserted after it.
struct PortPlan {
  SmallVector<LeafPlan> leaves;
  SmallVector<ResidueLeaf> residueLeaves;
  FIRRTLBaseType residue;
  explicit operator bool() const { return !leaves.empty(); }
};
} // namespace

/// The capability a realized leaf carries.
static Type getRealizedType(const LeafPlan &leaf) {
  if (leaf.isInput)
    return SocketType::get(leaf.dataType, leaf.color);
  return RefType::get(leaf.dataType, /*forceable=*/false, leaf.color);
}

/// The type with every colored leaf removed, or null when nothing is left.
/// Fails on a type this pass does not split: a colored leaf that is not
/// ground, or a leaf a proxy wire cannot carry.
// NOLINTBEGIN(misc-no-recursion)
static FailureOr<FIRRTLBaseType> getResidue(FIRRTLBaseType type) {
  if (type.containsAnalog() || type.containsConst())
    return failure();
  if (!type.containsColor())
    return type;
  if (auto bundle = type_dyn_cast<BundleType>(type)) {
    SmallVector<BundleType::BundleElement> elements;
    for (auto element : bundle) {
      auto residue = getResidue(element.type);
      if (failed(residue))
        return failure();
      if (*residue)
        elements.push_back({element.name, element.isFlip, *residue});
    }
    if (elements.empty())
      return FIRRTLBaseType();
    return FIRRTLBaseType(BundleType::get(type.getContext(), elements));
  }
  if (auto vector = type_dyn_cast<FVectorType>(type)) {
    auto residue = getResidue(vector.getElementType());
    if (failed(residue))
      return failure();
    if (!*residue)
      return FIRRTLBaseType();
    return FIRRTLBaseType(FVectorType::get(*residue, vector.getNumElements()));
  }
  if (type.isGround())
    return FIRRTLBaseType();
  return failure();
}

/// Record the leaves of `type`, which `getResidue` accepted.
static void collectLeaves(FIRRTLBaseType type, bool isInput,
                          SmallVectorImpl<unsigned> &path,
                          SmallVectorImpl<unsigned> &residuePath,
                          std::string name, PortPlan &plan) {
  if (!type.containsColor()) {
    ResidueLeaf leaf;
    leaf.path.assign(path.begin(), path.end());
    leaf.residuePath.assign(residuePath.begin(), residuePath.end());
    leaf.isInput = isInput;
    plan.residueLeaves.push_back(std::move(leaf));
    return;
  }
  if (auto bundle = type_dyn_cast<BundleType>(type)) {
    unsigned kept = 0;
    for (auto [index, element] : llvm::enumerate(bundle)) {
      path.push_back(index);
      residuePath.push_back(kept);
      collectLeaves(element.type, isInput ^ element.isFlip, path, residuePath,
                    name + "_" + element.name.getValue().str(), plan);
      residuePath.pop_back();
      path.pop_back();
      if (*getResidue(element.type))
        ++kept;
    }
    return;
  }
  if (auto vector = type_dyn_cast<FVectorType>(type)) {
    for (unsigned index = 0, e = vector.getNumElements(); index != e; ++index) {
      path.push_back(index);
      residuePath.push_back(index);
      collectLeaves(vector.getElementType(), isInput, path, residuePath,
                    name + "_" + std::to_string(index), plan);
      residuePath.pop_back();
      path.pop_back();
    }
    return;
  }
  assert(type.isGround() && "getResidue accepts only ground colored leaves");
  LeafPlan leaf;
  leaf.path.assign(path.begin(), path.end());
  leaf.name = std::move(name);
  leaf.color = type.getColor();
  leaf.dataType = type.getAllColorDroppedType();
  leaf.isInput = isInput;
  plan.leaves.push_back(std::move(leaf));
}
// NOLINTEND(misc-no-recursion)

/// Plan one port from its name, type and direction.  Every instance computes
/// the same plan from its result types, which equal the module's port types.
static PortPlan planPort(StringRef name, Type type, Direction direction) {
  auto base = type_dyn_cast<FIRRTLBaseType>(type);
  if (!base || !base.containsColor())
    return {};
  auto residue = getResidue(base);
  if (failed(residue))
    return {};
  PortPlan plan;
  plan.residue = *residue;
  SmallVector<unsigned> path, residuePath;
  collectLeaves(base, direction == Direction::In, path, residuePath, name.str(),
                plan);
  return plan;
}

/// Plan every port of a module, or nothing when its signature is not this
/// pass's to change.
static SmallVector<PortPlan, 0> planModule(FModuleLike module) {
  SmallVector<PortPlan, 0> plans;
  auto fmodule = dyn_cast<FModuleOp>(module.getOperation());
  if (!fmodule)
    return plans;
  // A capability's name must not collide with another port's.
  DenseSet<StringAttr> names;
  for (auto name : fmodule.getPortNames())
    names.insert(cast<StringAttr>(name));
  bool any = false;
  for (unsigned i = 0, e = fmodule.getNumPorts(); i != e; ++i) {
    PortPlan plan;
    if (!fmodule.getPortSymbolAttr(i) &&
        fmodule.getAnnotationsAttrForPort(i).empty())
      plan = planPort(fmodule.getPortName(i), fmodule.getPortType(i),
                      fmodule.getPortDirection(i));
    for (auto [index, leaf] : llvm::enumerate(plan.leaves)) {
      // The slot keeps the port's own name.
      if (index == 0 && !plan.residue)
        continue;
      auto *context = fmodule.getContext();
      auto candidate = StringAttr::get(context, leaf.name);
      for (unsigned n = 0; names.contains(candidate); ++n)
        candidate =
            StringAttr::get(context, leaf.name + "_" + std::to_string(n));
      names.insert(candidate);
      leaf.name = candidate.str();
    }
    if (!plan.leaves.empty() && !plan.residue)
      plan.leaves.front().name = fmodule.getPortName(i).str();
    any |= static_cast<bool>(plan);
    plans.push_back(std::move(plan));
  }
  if (!any)
    plans.clear();
  return plans;
}

/// The port insertions a plan makes: every capability after the slot's own.
static SmallVector<std::pair<unsigned, PortInfo>>
getInsertions(MLIRContext *context, ArrayRef<PortPlan> plans,
              function_ref<Location(unsigned)> getLoc) {
  SmallVector<std::pair<unsigned, PortInfo>> insertions;
  for (auto [index, plan] : llvm::enumerate(plans)) {
    if (!plan)
      continue;
    auto leaves = ArrayRef(plan.leaves);
    if (!plan.residue)
      leaves = leaves.drop_front();
    for (auto &leaf : leaves)
      insertions.push_back(
          {index + 1,
           PortInfo(StringAttr::get(context, leaf.name), getRealizedType(leaf),
                    Direction::Out, {}, getLoc(index))});
  }
  return insertions;
}

/// The new index of every old port after `insertions`, and of every
/// capability, in plan order.
static void mapIndices(ArrayRef<PortPlan> plans, size_t numOldPorts,
                       ArrayRef<std::pair<unsigned, PortInfo>> insertions,
                       SmallVectorImpl<unsigned> &slots,
                       SmallVectorImpl<SmallVector<unsigned>> &leafIndices) {
  size_t inserted = 0;
  for (size_t i = 0; i < numOldPorts; ++i) {
    while (inserted < insertions.size() && insertions[inserted].first <= i)
      ++inserted;
    slots.push_back(i + inserted);
  }
  inserted = 0;
  for (auto [index, plan] : llvm::enumerate(plans)) {
    SmallVector<unsigned> indices;
    if (plan) {
      if (!plan.residue)
        indices.push_back(slots[index]);
      // The insertions for this port follow its slot, in leaf order.
      while (inserted < insertions.size() &&
             insertions[inserted].first == index + 1) {
        indices.push_back(slots[index] + 1 +
                          (indices.size() - (plan.residue ? 0 : 1)));
        ++inserted;
      }
    }
    leafIndices.push_back(std::move(indices));
  }
}

/// The value `root` takes at `path`, through subfields and subindices.
static Value getPath(ImplicitLocOpBuilder &builder, Value root,
                     ArrayRef<unsigned> path) {
  for (auto index : path) {
    if (type_isa<BundleType>(root.getType()))
      root = SubfieldOp::create(builder, root, index);
    else
      root = SubindexOp::create(builder, root, index);
  }
  return root;
}

/// Move the builder into layer blocks of `color`, creating at its insertion
/// point the levels it is not already inside, outermost first.  A nested
/// layer's block must sit in its parent's.  Fails when the builder stands in a
/// block of a layer that is not on the path to `color`.
static LogicalResult enterColor(ImplicitLocOpBuilder &builder,
                                SymbolRefAttr color) {
  size_t have = 0;
  if (auto enclosing = dyn_cast_or_null<LayerBlockOp>(
          builder.getInsertionBlock()->getParentOp())) {
    auto outer = enclosing.getLayerName();
    if (isColorAtMost(color, outer))
      return success();
    if (!isColorAtMost(outer, color))
      return failure();
    have = outer.getNestedReferences().size() + 1;
  }
  auto nested = color.getNestedReferences();
  for (size_t k = have; k <= nested.size(); ++k) {
    auto block = LayerBlockOp::create(
        builder,
        SymbolRefAttr::get(color.getRootReference(), nested.take_front(k)));
    block->getRegion(0).push_back(new Block());
    builder.setInsertionPointToStart(block.getBody());
  }
  return success();
}

/// The slot type a plan gives its port: the residue, or the first
/// capability.
static Type getSlotType(const PortPlan &plan) {
  if (plan.residue)
    return plan.residue;
  return getRealizedType(plan.leaves.front());
}

/// A ground colored port the body only connects to an instance's colored port
/// of the same type is a pass-through: it hands up the instance's capability,
/// or is defined from the instance's probe, where the instance's side was
/// realized, and needs no target or source of its own.  Returns true if it
/// was forwarded.
static bool forwardPassThrough(BlockArgument arg, Value proxy) {
  if (!proxy.hasOneUse())
    return false;
  auto connect = dyn_cast<FConnectLike>(*proxy.getUsers().begin());
  if (!isa_and_nonnull<ConnectOp, MatchingConnectOp>(connect))
    return false;
  bool isInput = type_isa<SocketType>(arg.getType());
  if ((connect.getSrc() == proxy) != isInput)
    return false;
  auto other = isInput ? connect.getDest() : connect.getSrc();
  auto otherWire = other.getDefiningOp<WireOp>();
  if (!otherWire || !other.hasNUses(2))
    return false;

  // The instance's side: its capability driven from that proxy, or its probe
  // resolved into it.
  Operation *realization = nullptr;
  RefResolveOp resolve;
  Value cap;
  for (auto *user : other.getUsers()) {
    if (user == connect.getOperation())
      continue;
    if (auto drive = dyn_cast<DriveOp>(user); drive && isInput) {
      realization = drive;
      cap = drive.getDest();
    } else if (auto read = dyn_cast<FConnectLike>(user);
               read && !isInput && read.getDest() == other) {
      resolve = read.getSrc().getDefiningOp<RefResolveOp>();
      if (!resolve || !resolve->hasOneUse())
        return false;
      realization = read;
      cap = resolve.getRef();
    }
  }
  if (!realization || cap.getType() != arg.getType() ||
      !cap.getDefiningOp<InstanceOp>())
    return false;

  // The instance's side may stand no deeper than where the port exists.
  auto module = cast<FModuleOp>(arg.getOwner()->getParentOp());
  auto layers = module.getLayersAttr().getAsRange<SymbolRefAttr>();
  LayerSet existence(layers.begin(), layers.end());
  existence.insert(isInput ? type_cast<SocketType>(arg.getType()).getLayer()
                           : type_cast<RefType>(arg.getType()).getLayer());
  if (!llvm::all_of(getAmbientLayersAt(realization), [&](auto layer) {
        return isLayerCompatibleWith(layer, existence);
      }))
    return false;

  ImplicitLocOpBuilder builder(realization->getLoc(), realization);
  if (isInput)
    SocketDelegateOp::create(builder, arg, cap);
  else
    RefDefineOp::create(builder, arg, cap);
  realization->erase();
  if (resolve)
    resolve.erase();
  connect.erase();
  otherWire.erase();
  proxy.getDefiningOp()->erase();
  return true;
}

static void rewriteModule(FModuleOp module, ArrayRef<PortPlan> plans) {
  auto *context = module.getContext();
  auto *body = module.getBodyBlock();
  auto numOldPorts = module.getNumPorts();
  SmallVector<Attribute> newTypes(module.getPortTypes());
  SmallVector<Attribute> newNames(module.getPortNames());
  auto newDirections =
      direction::unpackAttribute(module.getPortDirectionsAttr());

  // The proxy stands where the port stood, with the port's colored type, so
  // the body reads and writes it exactly as it did the port.
  SmallVector<Value> proxies(numOldPorts);
  for (auto [index, plan] : llvm::enumerate(plans)) {
    if (!plan)
      continue;
    auto arg = body->getArgument(index);
    ImplicitLocOpBuilder builder(module.getPortLocation(index), context);
    builder.setInsertionPointToStart(body);
    auto proxy =
        WireOp::create(builder, arg.getType(), module.getPortName(index),
                       NameKindEnum::DroppableName);
    arg.replaceAllUsesWith(proxy.getResult());
    proxies[index] = proxy.getResult();

    auto slotType = getSlotType(plan);
    arg.setType(slotType);
    newTypes[index] = TypeAttr::get(slotType);
    if (!plan.residue) {
      newDirections[index] = Direction::Out;
      newNames[index] = StringAttr::get(context, plan.leaves.front().name);
    }
  }
  module.setPortTypesAttr(ArrayAttr::get(context, newTypes));
  module.setPortNamesAttr(ArrayAttr::get(context, newNames));
  module.setPortDirectionsAttr(
      direction::packAttribute(context, ArrayRef(newDirections)));

  auto insertions = getInsertions(context, plans, [&](unsigned index) {
    return module.getPortLocation(index);
  });
  if (!insertions.empty())
    module.insertPorts(insertions);
  SmallVector<unsigned> slots;
  SmallVector<SmallVector<unsigned>> leafIndices;
  mapIndices(plans, numOldPorts, insertions, slots, leafIndices);

  for (auto [index, plan] : llvm::enumerate(plans)) {
    if (!plan)
      continue;
    Value proxy = proxies[index];
    ImplicitLocOpBuilder builder(module.getPortLocation(index), context);
    builder.setInsertionPointToEnd(body);

    // The uncolored leaves stay in the port.
    if (plan.residue) {
      auto residue = body->getArgument(slots[index]);
      for (auto &leaf : plan.residueLeaves) {
        auto inner = getPath(builder, proxy, leaf.path);
        auto outer = getPath(builder, residue, leaf.residuePath);
        if (leaf.isInput)
          emitConnect(builder, inner, outer);
        else
          emitConnect(builder, outer, inner);
      }
    }

    for (auto [leaf, capIndex] :
         llvm::zip_equal(plan.leaves, leafIndices[index])) {
      auto arg = body->getArgument(capIndex);
      auto capType = getRealizedType(leaf);
      if (leaf.path.empty() && forwardPassThrough(arg, proxy))
        continue;
      builder.setInsertionPointToEnd(body);
      auto entered = enterColor(builder, leaf.color);
      assert(succeeded(entered) && "a module body is in no layer block");
      (void)entered;
      auto data = getPath(builder, proxy, leaf.path);
      if (leaf.isInput) {
        // The target: a socket of the port's color declared in the block, so
        // it exists exactly when the color does.  Its capability leaves
        // through the port; its data feeds the proxy, which a block may drive
        // because the proxy is colored at least its layer.
        auto socket =
            SocketOp::create(builder, leaf.dataType, leaf.name + "_target",
                             NameKindEnum::DroppableName, {}, leaf.color);
        SocketDelegateOp::create(builder, arg, socket.getCap());
        emitConnect(builder, data, socket.getData());
      } else {
        // The source: a color-dropped wire in the block holds the proxy's
        // value, and the port probes it.
        auto wire = WireOp::create(builder, leaf.dataType, leaf.name + "_value",
                                   NameKindEnum::DroppableName);
        emitConnect(builder, wire.getResult(), data);
        Value send = RefSendOp::create(builder, wire.getResult());
        if (send.getType() != capType)
          send = RefCastOp::create(builder, capType, send);
        RefDefineOp::create(builder, arg, send);
      }
    }
  }
}

static LogicalResult rewriteInstance(InstanceOp inst,
                                     ArrayRef<PortPlan> plans) {
  auto *context = inst.getContext();
  auto numOldPorts = inst.getNumResults();
  auto newDirections = direction::unpackAttribute(inst.getPortDirectionsAttr());
  SmallVector<Attribute> newNames(inst.getPortNames().begin(),
                                  inst.getPortNames().end());
  ImplicitLocOpBuilder builder(inst.getLoc(), inst);
  builder.setInsertionPointAfter(inst);

  // The proxy stands where the result stood, so the parent's connects and
  // reads are untouched.
  SmallVector<Value> proxies(numOldPorts);
  for (auto [index, plan] : llvm::enumerate(plans)) {
    if (!plan)
      continue;
    auto result = inst.getResult(index);
    auto name = (inst.getName() + "_" + inst.getPortName(index)).str();
    auto proxy = WireOp::create(builder, result.getType(), name,
                                NameKindEnum::DroppableName);
    result.replaceAllUsesWith(proxy.getResult());
    proxies[index] = proxy.getResult();
    result.setType(getSlotType(plan));
    if (!plan.residue) {
      newDirections[index] = Direction::Out;
      newNames[index] = StringAttr::get(context, plan.leaves.front().name);
    }
  }
  inst.setPortDirectionsAttr(
      direction::packAttribute(context, ArrayRef(newDirections)));
  inst.setPortNamesAttr(ArrayAttr::get(context, newNames));

  auto insertions =
      getInsertions(context, plans, [&](unsigned) { return inst.getLoc(); });
  auto newInst = inst;
  if (!insertions.empty()) {
    newInst =
        cast<InstanceOp>(cast<FInstanceLike>(inst.getOperation())
                             .cloneWithInsertedPortsAndReplaceUses(insertions)
                             .getOperation());
    inst.erase();
  }
  SmallVector<unsigned> slots;
  SmallVector<SmallVector<unsigned>> leafIndices;
  mapIndices(plans, numOldPorts, insertions, slots, leafIndices);

  for (auto [index, plan] : llvm::enumerate(plans)) {
    if (!plan)
      continue;
    Value proxy = proxies[index];
    builder.setInsertionPointAfter(proxy.getDefiningOp());

    // The uncolored leaves stay in the port.
    if (plan.residue) {
      auto residue = newInst.getResult(slots[index]);
      for (auto &leaf : plan.residueLeaves) {
        auto inner = getPath(builder, residue, leaf.residuePath);
        auto outer = getPath(builder, proxy, leaf.path);
        if (leaf.isInput)
          emitConnect(builder, inner, outer);
        else
          emitConnect(builder, outer, inner);
      }
    }

    for (auto [leaf, capIndex] :
         llvm::zip_equal(plan.leaves, leafIndices[index])) {
      auto result = newInst.getResult(capIndex);
      OpBuilder::InsertionGuard guard(builder);
      if (failed(enterColor(builder, leaf.color)))
        return newInst.emitOpError("stands in a layer block that does not lie "
                                   "on the path to its colored port's layer ")
               << leaf.color << "; no layer block can hold the port's "
               << "connection";
      auto data = getPath(builder, proxy, leaf.path);
      if (leaf.isInput) {
        // The claim: what the parent connected to the input now drives the
        // capability, in the block of its color.
        DriveOp::create(builder, result, data);
      } else {
        // The read: the probe resolved in the block of its color, into the
        // proxy, which a block may drive because it is colored at least its
        // layer.
        auto read = RefResolveOp::create(builder, result);
        emitConnect(builder, data, read);
      }
    }
  }
  return success();
}

namespace {
struct LowerColoredPortsPass
    : public circt::firrtl::impl::LowerColoredPortsBase<LowerColoredPortsPass> {
  void runOnOperation() override;
};
} // namespace

void LowerColoredPortsPass::runOnOperation() {
  auto circuit = getOperation();
  auto &instanceGraph = getAnalysis<InstanceGraph>();

  // Plan every module first, from signatures only.
  DenseMap<Operation *, SmallVector<PortPlan, 0>> plans;
  for (auto module : circuit.getOps<FModuleLike>()) {
    auto plan = planModule(module);
    if (!plan.empty())
      plans[module] = std::move(plan);
  }
  if (plans.empty())
    return markAllAnalysesPreserved();

  // An instance choice is not replayed; refuse rather than leave its
  // alternatives disagreeing with their module.
  bool choiceRefused = false;
  circuit.walk([&](InstanceChoiceOp choice) {
    for (auto target : choice.getReferencedModuleNamesAttr()) {
      auto *node = instanceGraph.lookup(cast<StringAttr>(target));
      auto *module = node ? node->getModule().getOperation() : nullptr;
      if (plans.count(module)) {
        choice.emitOpError("instantiates a module with a colored port; "
                           "realizing colored ports through an instance "
                           "choice is not implemented");
        choiceRefused = true;
        break;
      }
    }
  });
  if (choiceRefused)
    return signalPassFailure();

  SmallVector<FModuleOp> modules(circuit.getOps<FModuleOp>());
  auto result = failableParallelForEach(
      &getContext(), modules, [&](FModuleOp module) -> LogicalResult {
        // Rewriting an instance may replace it, so collect them first.
        SmallVector<std::pair<InstanceOp, ArrayRef<PortPlan>>> instances;
        module.walk([&](InstanceOp inst) {
          auto *target = inst.getReferencedModule(instanceGraph).getOperation();
          auto it = plans.find(target);
          if (it != plans.end())
            instances.push_back({inst, it->second});
        });
        for (auto [inst, instPlans] : instances)
          if (failed(rewriteInstance(inst, instPlans)))
            return failure();
        auto it = plans.find(module);
        if (it != plans.end())
          rewriteModule(module, it->second);
        return success();
      });
  if (failed(result))
    signalPassFailure();
}
