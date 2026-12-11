//===- LinkCircuits.cpp - Merge FIRRTL circuits --------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass links multiple circuits into a single one.
//
//===----------------------------------------------------------------------===//

#include "circt/Dialect/FIRRTL/FIRRTLAnnotationHelper.h"
#include "circt/Dialect/FIRRTL/FIRRTLAnnotations.h"
#include "circt/Dialect/FIRRTL/FIRRTLOps.h"
#include "circt/Dialect/FIRRTL/FIRRTLTypes.h"
#include "circt/Dialect/FIRRTL/Passes.h"
#include "circt/Support/Namespace.h"
#include "mlir/IR/AttrTypeSubElements.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Support/LLVM.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include <iterator>

namespace circt {
namespace firrtl {
#define GEN_PASS_DEF_LINKCIRCUITS
#include "circt/Dialect/FIRRTL/Passes.h.inc"
} // namespace firrtl
} // namespace circt

using namespace mlir;
using namespace circt;
using namespace firrtl;

namespace {
struct LinkCircuitsPass
    : public circt::firrtl::impl::LinkCircuitsBase<LinkCircuitsPass> {
  using Base::Base;

  void runOnOperation() override;
  LogicalResult mergeCircuits();
  LinkCircuitsPass(StringRef baseCircuitNameOption, bool noMangleOption) {
    baseCircuitName = std::string(baseCircuitNameOption);
    noMangle = noMangleOption;
  }
};
} // namespace

template <typename CallableT>
static DictionaryAttr transformAnnotationTarget(DictionaryAttr anno,
                                                CallableT transformTokensFn) {
  return DictionaryAttr::getWithSorted(
      anno.getContext(),
      to_vector(map_range(
          anno.getValue(), [&](NamedAttribute namedAttr) -> NamedAttribute {
            if (namedAttr.getName() == "target")
              if (auto target = dyn_cast<StringAttr>(namedAttr.getValue()))
                if (auto tokens = tokenizePath(target.getValue()))
                  return {
                      namedAttr.getName(),
                      StringAttr::get(target.getContext(),
                                      transformTokensFn(tokens.value()).str())};
            return namedAttr;
          })));
}

static bool isPublicModule(Operation *op) {
  auto module = dyn_cast<FModuleOp>(op);
  return module && module.isPublic();
}

/// Return true if the two extmodules declare the same external module, or if
/// one is a parameterless placeholder for the other.
static bool areMergeableExtModules(FExtModuleOp a, FExtModuleOp b) {
  constexpr const StringRef attrsToCompare[] = {
      "portDirections", "portSymbols", "portNames",
      "portTypes",      "knownLayers", "layers",
  };
  if (!all_of(attrsToCompare, [&](StringRef attr) {
        return a->getAttr(attr) == b->getAttr(attr);
      }))
    return false;
  auto aParams = a.getParameters();
  auto bParams = b.getParameters();
  if (aParams == bParams)
    return a.getDefnameAttr() == b.getDefnameAttr();
  // FIXME: definition and declaration may have different defname and
  // declaration has no parameters.
  return aParams.empty() || bParams.empty();
}

/// Decide which symbols to rename before the circuits are merged.
/// Private symbols are renamed if `mangleAll` is set or if another circuit uses
/// the same name.
/// Symbols that link by name are kept: extmodules, and classes that define an
/// extclass of another circuit.
/// Private extmodules that cannot merge with the first extmodule of the same
/// name are renamed, unless a public module defines that name.
static LogicalResult planRenames(ArrayRef<CircuitOp> circuits, bool mangleAll,
                                 SmallVectorImpl<SymbolOpInterface> &renames) {
  llvm::MapVector<StringAttr, SmallVector<SymbolOpInterface, 2>> symbols;
  for (auto circuit : circuits)
    for (auto symbol : circuit.getOps<SymbolOpInterface>())
      symbols[symbol.getNameAttr()].push_back(symbol);

  for (auto &[name, ops] : symbols) {
    bool collides = ops.size() > 1;
    auto classes = llvm::count_if(
        ops, [](SymbolOpInterface op) { return isa<ClassOp>(op); });
    auto extClass = llvm::find_if(
        ops, [](SymbolOpInterface op) { return isa<ExtClassOp>(op); });
    bool hasExtClass = extClass != ops.end();
    if (hasExtClass && classes > 1) {
      auto diag = (*extClass)->emitError()
                  << "extclass " << name
                  << " matches a class in more than one circuit";
      for (auto op : ops)
        if (isa<ClassOp>(op))
          diag.attachNote(op.getLoc()) << "class defined here";
      return failure();
    }

    for (auto op : ops) {
      if (isa<FExtModuleOp>(op) || !op.isPrivate())
        continue;
      if (isa<ClassOp>(op) && hasExtClass)
        continue;
      if (mangleAll || collides)
        renames.push_back(op);
    }

    if (llvm::any_of(ops, isPublicModule))
      continue;
    FExtModuleOp first;
    for (auto op : ops) {
      auto extModule = dyn_cast<FExtModuleOp>(*op);
      if (!extModule)
        continue;
      if (!first)
        first = extModule;
      else if (extModule.isPrivate() &&
               !areMergeableExtModules(first, extModule))
        renames.push_back(extModule);
    }
  }
  return success();
}

/// Rename symbols of one circuit to names unique across all circuits.
static LogicalResult renameSymbols(CircuitOp circuit,
                                   ArrayRef<SymbolOpInterface> renames,
                                   Namespace &ns) {
  if (renames.empty())
    return success();

  auto *context = circuit.getContext();
  auto circuitName = circuit.getNameAttr();
  SymbolTable symbolTable(circuit);
  DenseMap<StringAttr, StringAttr> renamed;
  for (auto op : renames) {
    auto oldName = op.getNameAttr();
    auto newName = StringAttr::get(
        context, ns.newName(circuitName.getValue() + "_" + oldName.getValue()));
    if (failed(symbolTable.rename(op, newName)))
      return op->emitError("failed to rename private symbol");
    renamed[oldName] = newName;
  }

  // Class names inside types are not symbol uses.
  // Rename them everywhere a type can appear.
  mlir::AttrTypeReplacer replacer;
  replacer.addReplacement([&](ClassType type) -> std::optional<Type> {
    auto newName = renamed.lookup(type.getNameAttr().getAttr());
    bool changed = false;
    SmallVector<ClassElement> elements;
    for (auto element : type.getElements()) {
      auto newType = replacer.replace(element.type);
      changed |= newType != element.type;
      elements.emplace_back(element.name, newType, element.direction);
    }
    if (!newName && !changed)
      return std::nullopt;
    return ClassType::get(newName ? FlatSymbolRefAttr::get(newName)
                                  : type.getNameAttr(),
                          elements);
  });
  circuit.walk([&](Operation *op) {
    replacer.replaceElementsIn(op, /*replaceAttrs=*/true, /*replaceLocs=*/false,
                               /*replaceTypes=*/true);
  });

  // Circuit annotation targets name modules by string.
  SmallVector<Attribute> newAnnotations;
  for (auto attr : circuit.getAnnotationsAttr())
    newAnnotations.push_back(transformAnnotationTarget(
        cast<DictionaryAttr>(attr), [&](TokenAnnoTarget &tokens) {
          if (auto newName =
                  renamed.lookup(StringAttr::get(context, tokens.module)))
            tokens.module = newName.getValue();
          return tokens;
        }));
  circuit.setAnnotationsAttr(ArrayAttr::get(context, newAnnotations));
  return success();
}

static void collectLayerSymbols(LayerOp layer,
                                SmallVectorImpl<FlatSymbolRefAttr> &stack,
                                llvm::DenseSet<Attribute> &layers) {
  stack.push_back(FlatSymbolRefAttr::get(layer.getSymNameAttr()));
  layers.insert(SymbolRefAttr::get(stack.front().getAttr(),
                                   ArrayRef(stack).drop_front()));
  for (auto child : layer.getOps<LayerOp>())
    collectLayerSymbols(child, stack, layers);
  stack.pop_back();
}

static void collectLayerSymbols(CircuitOp circuit,
                                llvm::DenseSet<Attribute> &layers) {
  SmallVector<FlatSymbolRefAttr> stack;
  for (auto layer : circuit.getOps<LayerOp>())
    collectLayerSymbols(layer, stack, layers);
}

static LogicalResult
verifyKnownLayers(FExtModuleOp extModule,
                  const llvm::DenseSet<Attribute> &availableLayers) {
  auto knownLayersAttr = extModule.getKnownLayersAttr();
  if (!knownLayersAttr)
    return success();

  SmallVector<Attribute> missingLayers;
  for (auto attr : knownLayersAttr)
    if (!availableLayers.contains(attr))
      missingLayers.push_back(attr);

  if (missingLayers.empty())
    return success();

  auto diag = extModule.emitOpError()
              << "declares known layers that are not defined in the linked "
                 "circuit: ";
  llvm::interleaveComma(missingLayers, diag,
                        [&](Attribute attr) { diag << attr; });
  return failure();
}

static LogicalResult mergeLayer(LayerOp dst, LayerOp src) {
  if (dst.getConvention() != src.getConvention())
    return src.emitOpError("layer convention mismatch with existing layer");

  SymbolTable dstSymbolTable(dst);

  for (auto &op : llvm::make_early_inc_range(src.getBody().front())) {
    if (auto srcChildLayer = dyn_cast<LayerOp>(op))
      if (auto dstChildLayer = cast_if_present<LayerOp>(
              dstSymbolTable.lookup(srcChildLayer.getNameAttr()))) {
        if (failed(mergeLayer(dstChildLayer, srcChildLayer)))
          return failure();
        continue;
      }
    op.moveBefore(&dst.getBody().front(), dst.getBody().front().end());
  }
  return success();
}

/// Check that the ports of a declaration match the ports of the definition it
/// links to.
static LogicalResult checkPortsMatch(FModuleLike decl, FModuleLike def) {
  auto mismatch = [&]() {
    auto diag = decl->emitError()
                << "cannot link " << decl->getName() << " "
                << decl.getNameAttr() << " to its definition: ";
    diag.attachNote(def.getLoc()) << "definition here";
    return diag;
  };
  if (decl.getNumPorts() != def.getNumPorts())
    return mismatch() << "declaration has " << decl.getNumPorts()
                      << " ports, definition has " << def.getNumPorts();
  for (size_t i = 0, e = decl.getNumPorts(); i != e; ++i) {
    if (decl.getPortNameAttr(i) != def.getPortNameAttr(i))
      return mismatch() << "port " << i << " is named "
                        << decl.getPortNameAttr(i) << " in the declaration and "
                        << def.getPortNameAttr(i) << " in the definition";
    if (decl.getPortDirection(i) != def.getPortDirection(i))
      return mismatch() << "port " << decl.getPortNameAttr(i)
                        << " has a different direction";
    if (decl.getPortType(i) != def.getPortType(i))
      return mismatch() << "port " << decl.getPortNameAttr(i) << " has type "
                        << decl.getPortType(i) << " in the declaration and "
                        << def.getPortType(i) << " in the definition";
  }
  if (decl->getAttr("domainInfo") != def->getAttr("domainInfo"))
    return mismatch() << "port domain associations differ";
  return success();
}

/// Move the annotations of a declaration onto its definition.
/// Only trackers move: they stand for paths that target the declaration from
/// its own circuit.
/// Any other annotation is refused because its meaning for a definition is
/// unknown.
static LogicalResult moveTrackers(FExtModuleOp decl, FModuleOp def) {
  auto refuse = [&](Attribute anno) {
    auto diag = decl.emitError()
                << "cannot link extmodule " << decl.getNameAttr()
                << " to its definition: annotation "
                << cast<DictionaryAttr>(anno).get("class")
                << " on the declaration cannot be moved to the definition";
    diag.attachNote(def.getLoc()) << "definition here";
    return diag;
  };
  auto isTracker = [](Attribute anno) {
    return Annotation(anno).isClass("circt.tracker");
  };

  for (auto anno : decl.getAnnotationsAttr())
    if (!isTracker(anno))
      return refuse(anno);
  for (size_t i = 0, e = decl.getNumPorts(); i != e; ++i)
    for (auto anno : decl.getAnnotationsForPort(i))
      if (!isTracker(anno))
        return refuse(anno);

  if (!decl.getPortSymbols().empty())
    for (size_t i = 0, e = decl.getNumPorts(); i != e; ++i)
      if (auto sym = decl.getPortSymbolAttr(i);
          sym && sym != def.getPortSymbolAttr(i)) {
        auto diag = decl.emitError()
                    << "cannot link extmodule " << decl.getNameAttr()
                    << " to its definition: port " << decl.getPortNameAttr(i)
                    << " has inner symbol " << sym
                    << " which the definition does not have";
        diag.attachNote(def.getLoc()) << "definition here";
        return diag;
      }

  if (!decl.getAnnotationsAttr().empty()) {
    SmallVector<Attribute> annos(def.getAnnotationsAttr().getValue());
    llvm::append_range(annos, decl.getAnnotationsAttr());
    def.setAnnotationsAttr(ArrayAttr::get(def.getContext(), annos));
  }

  if (!decl.getPortAnnotationsAttr().empty()) {
    SmallVector<Attribute> portAnnos;
    for (size_t i = 0, e = def.getNumPorts(); i != e; ++i) {
      SmallVector<Attribute> annos(def.getAnnotationsForPort(i));
      llvm::append_range(annos, decl.getAnnotationsForPort(i));
      portAnnos.push_back(ArrayAttr::get(def.getContext(), annos));
    }
    def.setPortAnnotationsAttr(ArrayAttr::get(def.getContext(), portAnnos));
  }
  return success();
}

/// Link an extmodule to the public module that defines it.
static LogicalResult linkModule(FExtModuleOp decl, FModuleOp def) {
  auto refuse = [&]() {
    auto diag = decl.emitError()
                << "cannot link extmodule " << decl.getNameAttr()
                << " to its definition: ";
    diag.attachNote(def.getLoc()) << "definition here";
    return diag;
  };
  if (!def.isPublic())
    return def.emitOpError("should be a public symbol");
  if (!decl.getParameters().empty())
    return refuse() << "a module has no parameters";
  if (auto defname = decl.getDefnameAttr();
      defname && defname != def.getNameAttr())
    return refuse() << "its defname " << defname << " names a different module";
  if (decl.getLayersAttr() != def.getLayersAttr())
    return refuse() << "enabled layers differ";
  if (failed(checkPortsMatch(decl, def)))
    return failure();
  return moveTrackers(decl, def);
}

/// Move the annotations of one extmodule to an equivalent one, without
/// duplicating annotations they both carry.
static void mergeExtModuleAnnotations(FExtModuleOp from, FExtModuleOp into) {
  auto merge = [&](ArrayRef<Attribute> fromAnnos,
                   ArrayRef<Attribute> intoAnnos) -> ArrayAttr {
    SmallVector<Attribute> annos(intoAnnos);
    for (auto anno : fromAnnos)
      if (!llvm::is_contained(intoAnnos, anno))
        annos.push_back(anno);
    return ArrayAttr::get(into.getContext(), annos);
  };
  into.setAnnotationsAttr(merge(from.getAnnotationsAttr().getValue(),
                                into.getAnnotationsAttr().getValue()));
  if (from.getPortAnnotationsAttr().empty())
    return;
  SmallVector<Attribute> portAnnos;
  for (size_t i = 0, e = into.getNumPorts(); i != e; ++i)
    portAnnos.push_back(
        merge(from.getAnnotationsForPort(i), into.getAnnotationsForPort(i)));
  into.setPortAnnotationsAttr(ArrayAttr::get(into.getContext(), portAnnos));
}

/// Resolves symbol collisions during circuit merging. Handles:
///
/// 1. Extmodule + module: declaration is removed in favor of the definition
///    if their ports match. The definition must be public. Trackers on the
///    declaration move to the definition.
/// 2. Mergeable extmodules: one is removed and its annotations move to the
///    other.
/// 3. Extmodule with empty parameters: the placeholder (without parameters)
///    is removed in favor of the fully-parameterized one.
/// 4. Extclass + class: declaration is removed if their ports match.
/// 5. Extclasses with matching ports: duplicates are removed.
/// 6. Layers: recursively merged.
/// 7. Other public symbols: duplicates are removed if they are equivalent.
///
/// \param collidingOp The operation already present in the merged circuit
/// \param incomingOp The operation being added from another circuit
/// \return FailureOr<bool> Returns success with true if incomingOp was erased,
///         success with false if collidingOp was erased, or failure if the
///         collision cannot be resolved
///
/// \note The empty parameters workaround (case 3) should be removed once ODS
///       is updated to properly support placeholder declarations.
static FailureOr<bool>
handleCollidingOps(SymbolOpInterface collidingOp, SymbolOpInterface incomingOp,
                   const llvm::DenseSet<Attribute> &mergedLayers,
                   const llvm::DenseSet<Attribute> &incomingLayers) {
  if ((isa<FExtModuleOp>(collidingOp) && isa<FModuleOp>(incomingOp)) ||
      (isa<FExtModuleOp>(incomingOp) && isa<FModuleOp>(collidingOp))) {
    auto definition = collidingOp;
    auto declaration = incomingOp;
    if (!isa<FModuleOp>(collidingOp)) {
      definition = incomingOp;
      declaration = collidingOp;
    }

    auto extModule = cast<FExtModuleOp>(declaration);
    const auto &layersToCheck =
        (definition == incomingOp) ? incomingLayers : mergedLayers;
    if (failed(verifyKnownLayers(extModule, layersToCheck)) ||
        failed(linkModule(extModule, cast<FModuleOp>(definition))))
      return failure();

    declaration->erase();
    return declaration == incomingOp;
  }

  if (isa<FExtModuleOp>(collidingOp) && isa<FExtModuleOp>(incomingOp)) {
    auto colliding = cast<FExtModuleOp>(collidingOp);
    auto incoming = cast<FExtModuleOp>(incomingOp);
    if (areMergeableExtModules(colliding, incoming)) {
      // Keep the parameterized one if exactly one has parameters.
      auto declaration = incoming;
      auto kept = colliding;
      if (colliding.getParameters().empty() &&
          !incoming.getParameters().empty())
        std::swap(declaration, kept);
      mergeExtModuleAnnotations(declaration, kept);
      declaration->erase();
      return declaration == incoming;
    }
  }

  if ((isa<ExtClassOp>(collidingOp) && isa<ClassOp>(incomingOp)) ||
      (isa<ExtClassOp>(incomingOp) && isa<ClassOp>(collidingOp))) {
    auto declaration = isa<ExtClassOp>(collidingOp) ? collidingOp : incomingOp;
    auto definition = declaration == collidingOp ? incomingOp : collidingOp;
    if (failed(checkPortsMatch(cast<FModuleLike>(*declaration),
                               cast<FModuleLike>(*definition))))
      return failure();
    declaration->erase();
    return declaration == incomingOp;
  }

  if (isa<ExtClassOp>(collidingOp) && isa<ExtClassOp>(incomingOp)) {
    if (failed(checkPortsMatch(cast<FModuleLike>(*incomingOp),
                               cast<FModuleLike>(*collidingOp))))
      return failure();
    incomingOp->erase();
    return true;
  }

  if (isa<LayerOp>(collidingOp) && isa<LayerOp>(incomingOp)) {
    if (failed(
            mergeLayer(cast<LayerOp>(collidingOp), cast<LayerOp>(incomingOp))))
      return failure();
    incomingOp->erase();
    return true;
  }

  // Domains, options, and the like are declared identically by every circuit
  // that uses them.
  if (collidingOp->getName() == incomingOp->getName() &&
      collidingOp.isPublic() && incomingOp.isPublic() &&
      !isa<FModuleOp>(collidingOp) &&
      OperationEquivalence::isEquivalentTo(
          collidingOp, incomingOp, OperationEquivalence::ignoreValueEquivalence,
          /*markEquivalent=*/nullptr, OperationEquivalence::IgnoreLocations)) {
    incomingOp->erase();
    return true;
  }

  auto diag = incomingOp->emitError()
              << incomingOp->getName() << " " << incomingOp.getNameAttr()
              << " collides with a symbol of another circuit and cannot be "
                 "linked to it";
  diag.attachNote(collidingOp.getLoc())
      << "colliding " << collidingOp->getName() << " here";
  return failure();
}

/// The circuit attributes that configure the pipeline.
/// Every circuit must agree on them.
static constexpr StringLiteral circuitConfigAttrs[] = {
    "enable_layers", "disable_layers", "default_layer_specialization",
    "select_inst_choice"};

LogicalResult LinkCircuitsPass::mergeCircuits() {
  auto module = getOperation();

  SmallVector<CircuitOp> circuits;
  for (CircuitOp circuitOp : module.getOps<CircuitOp>())
    circuits.push_back(circuitOp);

  auto baseCircuit = llvm::find_if(circuits, [&](CircuitOp circuit) {
    return circuit.getName() == baseCircuitName;
  });
  if (baseCircuit == circuits.end())
    return module.emitError("base circuit '")
           << baseCircuitName << "' not found";

  for (auto attrName : circuitConfigAttrs)
    for (auto circuit : circuits)
      if (circuit->getAttr(attrName) != (*baseCircuit)->getAttr(attrName))
        return circuit.emitError("circuit attribute '")
               << attrName << "' differs from base circuit '" << baseCircuitName
               << "'";

  if (!noMangle) {
    SmallVector<SymbolOpInterface> renames;
    if (failed(
            planRenames(circuits, /*mangleAll=*/!mangleCollidingOnly, renames)))
      return failure();
    Namespace ns;
    for (auto circuit : circuits)
      for (auto symbol : circuit.getOps<SymbolOpInterface>())
        ns.add(symbol.getName());
    for (auto circuit : circuits) {
      auto circuitRenames =
          llvm::filter_to_vector(renames, [&](SymbolOpInterface op) {
            return op->getParentOp() == circuit;
          });
      if (failed(renameSymbols(circuit, circuitRenames, ns)))
        return failure();
    }
  }

  auto builder = OpBuilder(module);
  builder.setInsertionPointToEnd(module.getBody());
  auto mergedCircuit =
      CircuitOp::create(builder, baseCircuit->getLoc(),
                        StringAttr::get(&getContext(), baseCircuitName));
  for (auto attrName : circuitConfigAttrs)
    if (auto attr = (*baseCircuit)->getAttr(attrName))
      mergedCircuit->setAttr(attrName, attr);
  SmallVector<Attribute> mergedAnnotations;

  llvm::DenseSet<Attribute> mergedLayers;
  SmallVector<FModuleOp> toInternalize;

  for (auto circuit : circuits) {
    if (internalize && circuit != *baseCircuit)
      for (auto fmodule : circuit.getOps<FModuleOp>())
        if (fmodule.isPublic())
          toInternalize.push_back(fmodule);

    llvm::DenseSet<Attribute> incomingLayers;
    collectLayerSymbols(circuit, incomingLayers);

    // Circuits that share configuration carry the same circuit annotations.
    // Keep one copy of each.
    for (auto attr : circuit.getAnnotations()) {
      auto anno = transformAnnotationTarget(
          cast<DictionaryAttr>(attr), [&](TokenAnnoTarget &tokens) {
            tokens.circuit = mergedCircuit.getName();
            return tokens;
          });
      if (!llvm::is_contained(mergedAnnotations, anno))
        mergedAnnotations.push_back(anno);
    }

    // reconstruct symbol table after each merge
    auto mergedSymbolTable = SymbolTable(mergedCircuit.getOperation());

    SmallVector<Operation *> opsToMove;
    for (auto &op : circuit.getOps())
      opsToMove.push_back(&op);
    for (auto *op : opsToMove) {
      if (auto symbolOp = dyn_cast<SymbolOpInterface>(op))
        if (auto collidingOp = cast_if_present<SymbolOpInterface>(
                mergedSymbolTable.lookup(symbolOp.getNameAttr()))) {
          auto opErased = handleCollidingOps(collidingOp, symbolOp,
                                             mergedLayers, incomingLayers);
          if (failed(opErased))
            return failure();
          if (opErased.value())
            continue;
        }

      op->moveBefore(mergedCircuit.getBodyBlock(),
                     mergedCircuit.getBodyBlock()->end());
    }

    mergedLayers.insert(incomingLayers.begin(), incomingLayers.end());
    circuit->erase();
  }

  mergedCircuit.setAnnotationsAttr(
      ArrayAttr::get(mergedCircuit.getContext(), mergedAnnotations));

  // Public modules are never erased by the merge.
  for (auto fmodule : toInternalize)
    fmodule.setPrivate();

  return mlir::detail::verifySymbolTable(mergedCircuit);
}

void LinkCircuitsPass::runOnOperation() {
  if (failed(mergeCircuits()))
    signalPassFailure();
}
