//===----------------------------------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef CIRCT_DIALECT_FIRRTL_LAYERSET_H
#define CIRCT_DIALECT_FIRRTL_LAYERSET_H

#include "circt/Support/LLVM.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "llvm/ADT/SmallSet.h"

namespace circt {
namespace firrtl {

/// Compares two `SymbolRefAttr` lexicographically, returning true if LHS should
/// be ordered before RHS.
struct LayerSetCompare {
  bool operator()(SymbolRefAttr lhs, SymbolRefAttr rhs) const {
    auto cmp = lhs.getRootReference().compare(rhs.getRootReference());
    if (cmp == -1)
      return true;
    if (cmp == 1)
      return false;
    auto lhsNested = lhs.getNestedReferences();
    auto rhsNested = rhs.getNestedReferences();
    auto lhsNestedSize = lhsNested.size();
    auto rhsNestedSize = rhsNested.size();
    auto e = std::min(lhsNestedSize, rhsNestedSize);
    for (unsigned i = 0; i < e; ++i) {
      auto cmp = lhsNested[i].getAttr().compare(rhsNested[i].getAttr());
      if (cmp == -1)
        return true;
      if (cmp == 1)
        return false;
    }
    return lhsNestedSize < rhsNestedSize;
  }
};

using LayerSet = SmallSet<SymbolRefAttr, 4, LayerSetCompare>;

/// The layers enabled at an operation: the layer blocks around it and the
/// layers its module enables.
LayerSet getAmbientLayersAt(Operation *op);

/// The layers under which the target a socket capability names exists: the
/// layer on the capability's type, together with the layers enabled where the
/// capability is declared.
LayerSet getSocketExistence(Value cap);

/// True if `layer` is in `layers` or is an ancestor of a layer in it, that is,
/// if every build that enables all of `layers` enables `layer`.
bool isLayerCompatibleWith(SymbolRefAttr layer, const LayerSet &layers);

} // namespace firrtl
} // namespace circt

#endif // CIRCT_DIALECT_FIRRTL_LAYERSET_H
