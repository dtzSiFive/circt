//===- CheckColorPreservation.cpp - Audit folds for color loss --*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines the CheckColorPreservation pass.
//
//===----------------------------------------------------------------------===//

#include "circt/Dialect/FIRRTL/FIRRTLOps.h"
#include "circt/Dialect/FIRRTL/FIRRTLUtils.h"
#include "circt/Dialect/FIRRTL/Passes.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace circt {
namespace firrtl {
#define GEN_PASS_DEF_CHECKCOLORPRESERVATION
#include "circt/Dialect/FIRRTL/Passes.h.inc"
} // namespace firrtl
} // namespace circt

using namespace circt;
using namespace firrtl;

namespace {
struct CheckColorPreservationPass
    : public circt::firrtl::impl::CheckColorPreservationBase<
          CheckColorPreservationPass> {
  void runOnOperation() override;
};
} // namespace

void CheckColorPreservationPass::runOnOperation() {
  auto *context = &getContext();

  // Collect the canonicalization patterns the way the canonicalizer does, so
  // that this pass audits the folds that actually run in a pipeline rather than
  // a hand-picked subset.
  RewritePatternSet patterns(context);
  for (auto *dialect : context->getLoadedDialects())
    dialect->getCanonicalizationPatterns(patterns);
  for (mlir::RegisteredOperationName op : context->getRegisteredOperations())
    op.getCanonicalizationPatterns(patterns, context);

  ColorPreservationListener listener;
  mlir::GreedyRewriteConfig config;
  config.setListener(&listener);

  // A failure to converge is not what this pass is looking for, so it is not an
  // error here.
  (void)applyPatternsGreedily(getOperation(), std::move(patterns), config);

  if (listener.sawColorLoss())
    signalPassFailure();
}
