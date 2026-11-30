//===- InnerSymbolDCE.cpp - Delete Unused Inner Symbols----------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===----------------------------------------------------------------------===//
//
// This pass removes inner symbols which have no uses.
//
//===----------------------------------------------------------------------===//

#include "circt/Dialect/FIRRTL/FIRRTLOpInterfaces.h"
#include "circt/Dialect/FIRRTL/FIRRTLOps.h"
#include "circt/Dialect/FIRRTL/Passes.h"
#include "circt/Dialect/HW/HWAttributes.h"
#include "circt/Dialect/HW/InnerRefUserMap.h"
#include "circt/Dialect/HW/InnerSymbolTable.h"
#include "mlir/IR/Threading.h"
#include "mlir/Pass/Pass.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "firrtl-inner-symbol-dce"

namespace circt {
namespace firrtl {
#define GEN_PASS_DEF_INNERSYMBOLDCE
#include "circt/Dialect/FIRRTL/Passes.h.inc"
} // namespace firrtl
} // namespace circt

using namespace mlir;
using namespace circt;
using namespace firrtl;
using namespace hw;

/// Drop the specified symbol.
/// Belongs in InnerSymbolTable, need to move port symbols accessors
/// into HW(ModuleLike) or perhaps a new inner-symbol interface that
/// dialects can optionally elect to use on their "ModuleLike"s.
/// For now, since InnerSymbolDCE is FIRRTL-only, define this here.
static void dropSymbol(const InnerSymTarget &target) {
  assert(target);
  assert(InnerSymbolTable::getInnerSymbol(target));

  if (target.isPort()) {
    auto mod = cast<FModuleLike>(target.getOp());
    assert(target.getPort() < mod.getNumPorts());
    auto base = mod.getPortSymbolAttr(target.getPort());
    cast<firrtl::FModuleLike>(*mod).setPortSymbolAttr(
        target.getPort(), base.erase(target.getField()));
    return;
  }

  auto symOp = cast<InnerSymbolOpInterface>(target.getOp());
  auto base = symOp.getInnerSymAttr();
  symOp.setInnerSymbolAttr(base.erase(target.getField()));
}

struct InnerSymbolDCEPass
    : public circt::firrtl::impl::InnerSymbolDCEBase<InnerSymbolDCEPass> {
  void runOnOperation() override;

private:
  void removeInnerSyms(FModuleLike mod, const InnerRefUserMap &innerRefUsers);
};

/// Remove all dead inner symbols from the specified module.
void InnerSymbolDCEPass::removeInnerSyms(FModuleLike mod,
                                         const InnerRefUserMap &innerRefUsers) {
  auto moduleName = mod.getModuleNameAttr();

  // Gather the referenced names without creating attributes for the others.
  DenseSet<StringAttr> referenced;
  for (auto ref : innerRefUsers.getRefsInto(moduleName))
    referenced.insert(ref.getName());

  // Walk inner symbols, removing any not referenced.
  InnerSymbolTable::walkSymbols(
      mod, [&](StringAttr name, const InnerSymTarget &target) {
        ++numInnerSymbolsFound;

        // Check if the name is referenced by any InnerRef.
        if (referenced.contains(name))
          return;

        dropSymbol(target);
        ++numInnerSymbolsRemoved;

        LLVM_DEBUG(llvm::dbgs() << DEBUG_TYPE << ": removed " << moduleName
                                << "::" << name << '\n';);
      });
}

void InnerSymbolDCEPass::runOnOperation() {
  CircuitOp circuit = getOperation();

  // Find all InnerRefAttrs, wherever they are held.
  InnerRefUserMap innerRefUsers(circuit);
  for (auto moduleName : innerRefUsers.getReferencedModules()) {
    for (auto ref : innerRefUsers.getRefsInto(moduleName)) {
      numInnerRefsFound += innerRefUsers.getUsers(ref).size();
      LLVM_DEBUG(llvm::dbgs() << DEBUG_TYPE << ": found reference to "
                              << moduleName << "::" << ref.getName() << '\n';);
    }
  }

  // Collect all FModuleLike operations, without walking their bodies.
  SmallVector<FModuleLike> modules;
  circuit.walk<WalkOrder::PreOrder>([&](Operation *op) {
    if (auto mod = dyn_cast<FModuleLike>(op)) {
      modules.push_back(mod);
      return WalkResult::skip();
    }
    return WalkResult::advance();
  });

  // Traverse all FModuleOps in parallel, removing any InnerSymAttrs that are
  // dead code.
  parallelForEach(&getContext(), modules, [&](FModuleLike mod) {
    removeInnerSyms(mod, innerRefUsers);
  });
}
