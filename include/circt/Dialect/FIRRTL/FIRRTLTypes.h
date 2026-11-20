//===- FIRRTLTypes.h - FIRRTL Type System -----------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines the type system for the FIRRTL Dialect.
//
//===----------------------------------------------------------------------===//

#ifndef CIRCT_DIALECT_FIRRTL_TYPES_H
#define CIRCT_DIALECT_FIRRTL_TYPES_H

#include "circt/Dialect/FIRRTL/FIRRTLDialect.h"
#include "circt/Dialect/FIRRTL/FIRRTLEnums.h"
#include "circt/Dialect/FIRRTL/FIRRTLTypeInterfaces.h"
#include "circt/Dialect/HW/HWTypeInterfaces.h"
#include "circt/Support/LLVM.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Types.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/TypeSwitch.h"

namespace circt {
namespace firrtl {
namespace detail {
struct FIRRTLBaseTypeStorage;
struct WidthTypeStorage;
struct BundleTypeStorage;
struct FVectorTypeStorage;
struct FEnumTypeStorage;
struct CMemoryTypeStorage;
struct RefTypeStorage;
struct SocketTypeStorage;
struct LHSTypeStorage;
struct BaseTypeAliasStorage;
struct OpenBundleTypeStorage;
struct OpenVectorTypeStorage;
struct ClassTypeStorage;
struct DomainTypeStorage;
} // namespace detail.

class AnyRefType;
class ClassType;
class ClockType;
class ResetType;
class AsyncResetType;
class SIntType;
class UIntType;
class AnalogType;
class BundleType;
class OpenBundleType;
class OpenVectorType;
class FVectorType;
class FEnumType;
class RefType;
class SocketType;
class LHSType;
class PropertyType;
class StringType;
class FIntegerType;
class DomainFieldAttr;
class ListType;
class OptionType;
class RegistryType;
class PathType;
class BoolType;
class DoubleType;
class BaseTypeAliasType;
class FStringType;
class DomainType;
class DomainOp;

/// A collection of bits indicating the recursive properties of a type.
struct RecursiveTypeProperties {
  /// Whether the type only contains passive elements.
  bool isPassive : 1;
  /// Whether the type contains a reference type.
  bool containsReference : 1;
  /// Whether the type contains an analog type.
  bool containsAnalog : 1;
  /// Whether the type contains a const type.
  bool containsConst : 1;
  /// Whether the type contains a type alias.
  bool containsTypeAlias : 1;
  /// Whether the type has any uninferred bit widths.
  bool hasUninferredWidth : 1;
  /// Whether the type has any uninferred reset.
  bool hasUninferredReset : 1;
  /// Whether the type is or contains a layer-colored type.
  bool containsColor : 1;
};

// This is a common base class for all FIRRTL types.
class FIRRTLType : public Type {
public:
  /// Support method to enable LLVM-style type casting.
  static bool classof(Type type) {
    return llvm::isa<FIRRTLDialect>(type.getDialect());
  }

  /// Return the recursive properties of the type, containing the `isPassive`,
  /// `containsAnalog`, and `hasUninferredWidth` bits, among others.
  RecursiveTypeProperties getRecursiveTypeProperties() const;

  //===--------------------------------------------------------------------===//
  // Convenience methods for accessing recursive type properties
  //===--------------------------------------------------------------------===//

  /// Returns true if this is or contains a 'const' type.
  bool containsConst() { return getRecursiveTypeProperties().containsConst; }

  /// Return true if this is or contains an Analog type.
  bool containsAnalog() { return getRecursiveTypeProperties().containsAnalog; }

  /// Return true if this is or contains a Reference type.
  bool containsReference() {
    return getRecursiveTypeProperties().containsReference;
  }

  /// Return true if this is an anonymous type (no type alias).
  bool containsTypeAlias() {
    return getRecursiveTypeProperties().containsTypeAlias;
  }

  /// Return true if this type contains an uninferred bit width.
  bool hasUninferredWidth() {
    return getRecursiveTypeProperties().hasUninferredWidth;
  }

  /// Return true if this type contains an uninferred bit reset.
  bool hasUninferredReset() {
    return getRecursiveTypeProperties().hasUninferredReset;
  }

  /// Return true if this type is or contains a layer-colored type.
  bool containsColor() const {
    return getRecursiveTypeProperties().containsColor;
  }

  //===--------------------------------------------------------------------===//
  // Type classifications
  //===--------------------------------------------------------------------===//

  /// Return true if this is a 'ground' type, aka a non-aggregate type.
  bool isGround();

  /// Returns true if this is a 'const' type that can only hold compile-time
  /// constant values
  bool isConst() const;

  /// The layer color of this type, or null when the type is uncolored.  Only
  /// leaf base types carry a color; an aggregate has none of its own.
  mlir::SymbolRefAttr getColor() const;

protected:
  using Type::Type;
};

// Common base class for all base FIRRTL types.
class FIRRTLBaseType
    : public FIRRTLType::TypeBase<FIRRTLBaseType, FIRRTLType,
                                  detail::FIRRTLBaseTypeStorage> {
public:
  using Base::Base;

  /// Returns true if this is a 'const' type that can only hold compile-time
  /// constant values
  bool isConst() const;

  /// Return true if this is a "passive" type - one that contains no "flip"
  /// types recursively within itself.
  bool isPassive() const { return getRecursiveTypeProperties().isPassive; }

  /// Return this type with any flip types recursively removed from itself.
  FIRRTLBaseType getPassiveType();

  /// Return this type with any type alias types recursively removed from
  /// itself.
  FIRRTLBaseType getAnonymousType();

  /// Return a 'const' or non-'const' version of this type.
  FIRRTLBaseType getConstType(bool isConst) const;

  /// Return this type with a 'const' modifiers dropped
  FIRRTLBaseType getAllConstDroppedType();

  /// The layer color of this type, or null when the type is uncolored.  A
  /// color is stored only on leaf base types; an aggregate has no color of its
  /// own and this returns null for one.
  mlir::SymbolRefAttr getColor() const;

  /// Return this leaf type with its layer color set to `color`.  Only a leaf
  /// carries a color, so this asserts on an aggregate; use `withColor` to
  /// color a whole type.
  FIRRTLBaseType getColorType(mlir::SymbolRefAttr color) const;

  /// Return this type with every leaf's layer color dropped.
  FIRRTLBaseType getAllColorDroppedType() const;

  /// Return this type with all ground types replaced with UInt<1>.  This is
  /// used for `mem` operations.
  FIRRTLBaseType getMaskType();

  /// Return this type with widths of all ground types removed. This
  /// enables two types to be compared by structure and name ignoring
  /// widths.
  FIRRTLBaseType getWidthlessType();

  /// If this is an IntType, AnalogType, or sugar type for a single bit (Clock,
  /// Reset, etc) then return the bitwidth.  Return -1 if the is one of these
  /// types but without a specified bitwidth.  Return -2 if this isn't a simple
  /// type.
  int32_t getBitWidthOrSentinel();

  /// Support method to enable LLVM-style type casting.
  static bool classof(Type type) {
    return llvm::isa<FIRRTLDialect>(type.getDialect()) &&
           !llvm::isa<PropertyType, RefType, SocketType, LHSType,
                      OpenBundleType, OpenVectorType, FStringType, DomainType>(
               type);
  }

  /// Returns true if this is a non-const "passive" that which is not analog.
  bool isRegisterType() {
    return isPassive() && !containsAnalog() && !containsConst();
  }

  /// Return true if this is a valid "reset" type.
  bool isResetType();
};

/// Returns true if this is a 'const' type whose value is guaranteed to be
/// unchanging at circuit execution time
bool isConst(Type type);

/// Returns true if the type is or contains a 'const' type whose value is
/// guaranteed to be unchanging at circuit execution time
bool containsConst(Type type);

//===----------------------------------------------------------------------===//
// Layer colors
//===----------------------------------------------------------------------===//
//
// A color is the build condition under which a value exists: a null color
// means "exists in every build", and a color naming layer A.B means "exists
// only when layer A.B is enabled".  Enabling a nested layer requires enabling
// its ancestors, so colors are ordered by the prefix order on the layer tree
// with the null color adjoined as the least element.  `c1 <= c2` reads "c2 is
// at least as colored as c1", i.e. c2 exists in no more builds than c1.
//
// The order is a meet-semilattice, not a lattice: two colors have a join only
// when one is a prefix of the other.  Sibling layers have no join, so
// combining values of sibling colors is a type error rather than a missing
// feature.
//
// The color lives on LEAF types only.  An aggregate has no color of its own:
// colouring an aggregate maps over its leaves.  There is therefore no node
// color that can drift out of sync with the leaves, no accessor that has to
// re-qualify an element as it is read out, and no "outer color" argument that
// every recursive walk has to thread and can silently forget.  A leaf's color
// is self-contained, which is also what lets LowerTypes preserve it without
// knowing about colors at all.

/// The layer color of a type, or null when the type is uncolored.
mlir::SymbolRefAttr getColor(Type type);

/// Returns true if the type is or contains a layer-colored type.
bool containsColor(Type type);

/// Return true if `sub` is a prefix of `sup` in the layer tree, i.e.
/// `sub <= sup`.  A null color is a prefix of every color.
bool isColorAtMost(mlir::SymbolRefAttr sub, mlir::SymbolRefAttr sup);

/// Return the join of two colors, or nullopt when they are incomparable.  The
/// layer hierarchy is a tree, so incomparable colors have no join.
std::optional<mlir::SymbolRefAttr> joinColors(mlir::SymbolRefAttr lhs,
                                              mlir::SymbolRefAttr rhs);

/// Return the meet of two colors: the longest common prefix, which is the
/// deepest layer both colors exist under.  Always defined.
mlir::SymbolRefAttr meetColors(mlir::SymbolRefAttr lhs,
                               mlir::SymbolRefAttr rhs);

/// Return `type` with `color` joined into the color of every leaf.  This is
/// the only way to colour an aggregate: there is no aggregate color to set.
/// Returns a null type when `color` is incomparable with some leaf's color.
/// Types that cannot carry a color, such as probes and properties, are
/// returned unchanged.
FIRRTLType withColor(FIRRTLType type, mlir::SymbolRefAttr color);
FIRRTLBaseType withColor(FIRRTLBaseType type, mlir::SymbolRefAttr color);

/// Return `type` with every colored leaf recolored to `map(color)`.  Uncolored
/// leaves are left alone, and a null result drops the leaf's color.  Types
/// that cannot carry a color are returned unchanged.
FIRRTLType
mapColors(FIRRTLType type,
          llvm::function_ref<mlir::SymbolRefAttr(mlir::SymbolRefAttr)> map);
FIRRTLBaseType
mapColors(FIRRTLBaseType type,
          llvm::function_ref<mlir::SymbolRefAttr(mlir::SymbolRefAttr)> map);

/// Return true if `type` has a leaf: a ground value, or the tag of an enum
/// with no other leaf.  A type with no leaf holds no data and is uncolored.
bool hasLeaf(FIRRTLType type);

/// Visit the color of every leaf of `type` in order, null for an uncolored
/// leaf.  The leaves of a vector's element are visited once.
void walkLeafColors(FIRRTLType type,
                    llvm::function_ref<void(mlir::SymbolRefAttr)> visit);

/// The floor color of a type: the meet of the colors of its leaves, i.e. the
/// deepest color the whole value is known to exist under.  Null when any leaf
/// is uncolored, and null for an aggregate with no leaves.  This is a derived
/// query, computed on demand; nothing stores it.
mlir::SymbolRefAttr getFloorColor(FIRRTLType type);

/// The ceiling color of a type: the join of the colors of its leaves, i.e. the
/// shallowest color that contains every leaf.  Returns nullopt when two leaf
/// colors are incomparable, since the layer hierarchy is a tree.
std::optional<mlir::SymbolRefAttr> getCeilColor(FIRRTLType type);

/// The colors of the partitions of `type`, in a deterministic order: the
/// uncolored partition first, then colored partitions by symbol order.  A
/// leaf belongs to the partition of its color, so the partitions of a type are
/// disjoint and together cover it.
SmallVector<mlir::SymbolRefAttr> getPartitionColors(FIRRTLType type);

/// The partition of `type` of color `color`: `type` projected onto the leaves
/// whose color is exactly `color`, with the color dropped.  Returns a null type
/// when no leaf of `type` has that color.  An aggregate survives in a partition
/// when any of its leaves does, which keeps an all-uncolored subtree whole.
FIRRTLType getColorPartition(FIRRTLType type, mlir::SymbolRefAttr color);

/// Return true if `type` contains an enum whose variants differ in color.  Such
/// an enum cannot be partitioned: its parts would need a tag each.
bool containsMixedColorEnum(FIRRTLType type);

/// A short, legal identifier fragment for a color: `@DV::@Trace` becomes
/// `DV_Trace`.  This is what turns a declaration name into the name of its
/// part of that color.
std::string getColorSuffix(mlir::SymbolRefAttr color);

/// Return true if `type` is an enum with more than one variant and no leaf.
/// Such an enum has a tag, and no leaf for the tag's color to ride on, so it
/// cannot be colored.
bool isLeaflessEnum(FIRRTLType type);

/// Return true if `type` is or contains a leafless enum.
bool containsLeaflessEnum(FIRRTLType type);

/// Walk two types in parallel to where they stop branching together: bundles
/// and enums field by field when their field counts agree, vectors of one
/// length by their element type, and aliases by the type they name.  An enum
/// with no leaf is not walked into.  `fn` gets each pair of types the walk
/// stops at, the path to them, and whether an odd number of flipped fields
/// lies on that path.  The path is written as an access below a value of the
/// type: field and variant names joined by dots, and `[0]` for the elements of
/// a vector, which all share one type.  The walk stops at the first failure.
LogicalResult walkTypePairs(
    FIRRTLType a, FIRRTLType b,
    llvm::function_ref<LogicalResult(FIRRTLType, FIRRTLType, StringRef, bool)>
        fn);

/// Return true if replacing a value of `oldType` by a value of `newType` obeys
/// the gain-only law: leafwise, every color of the old type is at most the
/// color of the corresponding leaf of the new type.  Where the two shapes do
/// not correspond there is no leaf pairing to check, so the conservative
/// statement is used instead: every leaf of the new type must be at least as
/// colored as every leaf of the old one.
///
/// This is the predicate a fold or a rewrite must satisfy to be
/// color-preserving.  It is deliberately not an equality: a replacement may
/// hand back MORE color than it was given, which is the direction that keeps
/// the value inside the layers it already lived in.
bool preservesColors(Type oldType, Type newType);

/// Return true if the type has zero bit width.
bool hasZeroBitWidth(FIRRTLType type);

/// Returns whether a value of `srcType` may be written to a destination of
/// `destType`.  This implements the definition of type equivalence in the
/// FIRRTL spec, with two directional rules on the leaves.  A 'const'
/// destination leaf takes only a 'const' source leaf.  The layer color of a
/// source leaf must be at most the color of the destination leaf it reaches:
/// data may gain color, never lose it, and sibling colors reach neither way.  A
/// flipped field is written the other way, so both rules swap sides on it.  If
/// the types being compared have any outer flips that encode FIRRTL module
/// directions (input or output), these should be stripped before using this
/// method.
bool areTypesEquivalent(FIRRTLType destType, FIRRTLType srcType,
                        bool destOuterTypeIsConst = false,
                        bool srcOuterTypeIsConst = false,
                        bool requireSameWidths = false);

/// Returns whether the two types are equivalent as `areTypesEquivalent` says,
/// except that layer colors are not compared.  This is for a write whose colors
/// depend on where its two sides are declared and where it is, which a type
/// cannot see: hardware declared in a layerblock exists only where the layer
/// does, whatever its type says, so a destination there may take more color
/// than its type carries.  A caller checks those colors itself.
bool areTypesEquivalentIgnoringColors(FIRRTLType destType, FIRRTLType srcType,
                                      bool destOuterTypeIsConst = false,
                                      bool srcOuterTypeIsConst = false,
                                      bool requireSameWidths = false);

/// Returns true if two types are weakly equivalent.  See the FIRRTL spec,
/// Section 4.6, for a full definition of this.  Roughly, the oriented types
/// (the types with any flips pushed to the leaves) must match.  This allows for
/// types with flips in different positions to be equivalent.
bool areTypesWeaklyEquivalent(FIRRTLType destType, FIRRTLType srcType,
                              bool destFlip = false, bool srcFlip = false,
                              bool destOuterTypeIsConst = false,
                              bool srcOuterTypeIsConst = false);

/// Returns whether the srcType can be const-casted to the destType.
bool areTypesConstCastable(FIRRTLType destType, FIRRTLType srcType,
                           bool srcOuterTypeIsConst = false);

/// Return true if destination ref type can be cast from source ref type,
/// per FIRRTL spec rules they must be identical or destination has
/// more general versions of the corresponding type in the source.
bool areTypesRefCastable(Type dstType, Type srcType);

/// Returns true if the destination is at least as wide as a source.  The source
/// and destination types must be equivalent non-analog types.  The types are
/// recursively connected to ensure that the destination is larger than the
/// source: ground types are compared on width, vector types are checked
/// recursively based on their elements and bundles are compared
/// field-by-field.  Types with unresolved widths are assumed to fit into or
/// hold their counterparts.
bool isTypeLarger(FIRRTLBaseType dstType, FIRRTLBaseType srcType);

/// Return true if anonymous types of given arguments are equivalent by pointer
/// comparison.
bool areAnonymousTypesEquivalent(FIRRTLBaseType lhs, FIRRTLBaseType rhs);
bool areAnonymousTypesEquivalent(mlir::Type lhs, mlir::Type rhs);

mlir::Type getPassiveType(mlir::Type anyBaseFIRRTLType);

/// Returns true if the given type has some flipped (aka unaligned) dataflow.
/// This will be true if the port contains either bi-directional signals or
/// analog types. Non-HW types (e.g., ref types) are never considered InOut.
bool isTypeInOut(mlir::Type type);

/// Return true if the given type contains any elements of hardware types.
bool hasHardwareElements(FIRRTLType type);

//===----------------------------------------------------------------------===//
// Width Qualified Ground Types
//===----------------------------------------------------------------------===//

/// Trait for types which have a width.
/// Users must implement:
/// ```c++
/// /// Return the width if known, or -1 if unknown.
/// int32_t getWidthOrSentinel();
/// ```
template <typename ConcreteType>
class WidthQualifiedTypeTrait
    : public mlir::TypeTrait::TraitBase<ConcreteType, WidthQualifiedTypeTrait> {
public:
  /// Return an optional containing the width, if the width is known (or empty
  /// if width is unknown).
  std::optional<int32_t> getWidth() const {
    auto width = static_cast<const ConcreteType *>(this)->getWidthOrSentinel();
    if (width < 0)
      return std::nullopt;
    return width;
  }

  /// Return true if this integer type has a known width.
  bool hasWidth() const {
    return 0 <= static_cast<const ConcreteType *>(this)->getWidthOrSentinel();
  }
};

//===----------------------------------------------------------------------===//
// IntType
//===----------------------------------------------------------------------===//

class SIntType;
class UIntType;

/// This is the common base class between SIntType and UIntType.
class IntType : public FIRRTLBaseType, public WidthQualifiedTypeTrait<IntType> {
public:
  using FIRRTLBaseType::FIRRTLBaseType;

  /// Return an SIntType or UIntType with the specified signedness, width, and
  /// constness.
  static IntType get(MLIRContext *context, bool isSigned,
                     int32_t widthOrSentinel = -1, bool isConst = false,
                     mlir::SymbolRefAttr color = {});

  bool isSigned() { return mlir::isa<SIntType>(*this); }
  bool isUnsigned() { return mlir::isa<UIntType>(*this); }

  /// Return the width of this type, or -1 if it has none specified.
  int32_t getWidthOrSentinel() const;

  /// Return a 'const' or non-'const' version of this type.
  IntType getConstType(bool isConst) const;

  /// Return this type with its layer color set to `color`.
  IntType getColorType(mlir::SymbolRefAttr color) const;

  static bool classof(Type type) { return mlir::isa<SIntType, UIntType>(type); }
};

//===----------------------------------------------------------------------===//
// PropertyTypes
//===----------------------------------------------------------------------===//

class PropertyType : public FIRRTLType {
public:
  /// Support method to enable LLVM-style type casting.
  static bool classof(Type type) {
    return llvm::isa<AnyRefType, ClassType, StringType, FIntegerType, ListType,
                     OptionType, RegistryType, PathType, BoolType, DoubleType>(
        type);
  }

protected:
  using FIRRTLType::FIRRTLType;
};

//===----------------------------------------------------------------------===//
// ClassElement
//===----------------------------------------------------------------------===//

struct ClassElement {
  ClassElement(StringAttr name, Type type, Direction direction)
      : name(name), type(type), direction(direction) {}

  StringAttr name;
  Type type;
  Direction direction;

  StringRef getName() const { return name.getValue(); }

  /// Return true if this is a simple output-only element.  If you want the
  /// direction of the port, use the \p direction field directly.
  bool isInput() const { return direction == Direction::In && !isInOut(); }

  /// Return true if this is a simple input-only element.  If you want the
  /// direction of the port, use the \p direction field directly.
  bool isOutput() const { return direction == Direction::Out && !isInOut(); }

  /// Return true if this is an inout port.  This will be true if the port
  /// contains either bi-directional signals or analog types.
  /// Non-HW types (e.g., ref types) are never considered InOut.
  bool isInOut() const { return isTypeInOut(type); }

  bool operator==(const ClassElement &rhs) const {
    return name == rhs.name && type == rhs.type;
  }

  bool operator!=(const ClassElement &rhs) const { return !(*this == rhs); }
};

// NOLINTNEXTLINE(readability-identifier-naming)
inline llvm::hash_code hash_value(const ClassElement &element) {
  return llvm::hash_combine(element.name, element.type, element.direction);
}

//===----------------------------------------------------------------------===//
// Type helpers
//===----------------------------------------------------------------------===//

// Get the bit width for this type, return None  if unknown. Unlike
// getBitWidthOrSentinel(), this can recursively compute the bitwidth of
// aggregate types. For bundle and vectors, recursively get the width of each
// field element and return the total bit width of the aggregate type. This
// returns None, if any of the bundle fields is a flip type, or ground type with
// unknown bit width.
std::optional<int64_t> getBitWidth(FIRRTLBaseType type,
                                   bool ignoreFlip = false);

// Parse a FIRRTL type without a leading `!firrtl.` dialect tag.
ParseResult parseNestedType(FIRRTLType &result, AsmParser &parser);
ParseResult parseNestedBaseType(FIRRTLBaseType &result, AsmParser &parser);
ParseResult parseNestedPropertyType(PropertyType &result, AsmParser &parser);

// Print a FIRRTL type without a leading `!firrtl.` dialect tag.
void printNestedType(Type type, AsmPrinter &os);

using FIRRTLValue = mlir::TypedValue<FIRRTLType>;
using FIRRTLBaseValue = mlir::TypedValue<FIRRTLBaseType>;
using FIRRTLPropertyValue = mlir::TypedValue<PropertyType>;

} // namespace firrtl
} // namespace circt

// Include generated types.
#define GET_TYPEDEF_CLASSES
#include "circt/Dialect/FIRRTL/FIRRTLTypes.h.inc"

namespace llvm {

// Type hash just like pointers.
template <>
struct DenseMapInfo<circt::firrtl::FIRRTLType> {
  using FIRRTLType = circt::firrtl::FIRRTLType;
  static unsigned getHashValue(FIRRTLType val) { return mlir::hash_value(val); }
  static bool isEqual(FIRRTLType LHS, FIRRTLType RHS) { return LHS == RHS; }
};

} // namespace llvm

namespace circt {
namespace firrtl {
//===--------------------------------------------------------------------===//
// Utility for type aliases
//===--------------------------------------------------------------------===//

/// A struct to check if there is a type derived from FIRRTLBaseType.
/// `ContainAliasableTypes<BaseTy>::value` returns true if `BaseTy` is derived
/// from `FIRRTLBaseType` and not `FIRRTLBaseType` itself, or is not FIRRTL type
/// to cover type interfaces.
template <typename head, typename... tail>
class ContainAliasableTypes {
public:
  static constexpr bool value = ContainAliasableTypes<head>::value ||
                                ContainAliasableTypes<tail...>::value;
};

template <typename BaseTy>
class ContainAliasableTypes<BaseTy> {
  static constexpr bool isFIRRTLBaseType =
      std::is_base_of<FIRRTLBaseType, BaseTy>::value &&
      !std::is_same_v<FIRRTLBaseType, BaseTy>;
  static constexpr bool isFIRRTLType =
      std::is_base_of<FIRRTLType, BaseTy>::value;

public:
  static constexpr bool value = isFIRRTLBaseType || !isFIRRTLType;
};

template <typename... BaseTy>
bool type_isa(Type type) { // NOLINT(readability-identifier-naming)
  // First check if the type is the requested type.
  if (isa<BaseTy...>(type))
    return true;

  // If the requested type is a subtype of FIRRTLBaseType, then check if it is a
  // type alias wrapping the requested type.
  if constexpr (ContainAliasableTypes<BaseTy...>::value) {
    if (auto alias = dyn_cast<BaseTypeAliasType>(type))
      return type_isa<BaseTy...>(alias.getInnerType());
  }

  return false;
}

// type_isa for a nullable argument.
template <typename... BaseTy>
bool type_isa_and_nonnull(Type type) { // NOLINT(readability-identifier-naming)
  if (!type)
    return false;
  return type_isa<BaseTy...>(type);
}

template <typename BaseTy>
BaseTy type_cast(Type type) { // NOLINT(readability-identifier-naming)
  assert(type_isa<BaseTy>(type) && "type must convert to requested type");

  // If the type is the requested type, return it.
  if (isa<BaseTy>(type))
    return cast<BaseTy>(type);

  // Otherwise, it must be a type alias wrapping the requested type.
  if constexpr (ContainAliasableTypes<BaseTy>::value) {
    if (auto alias = dyn_cast<BaseTypeAliasType>(type))
      return type_cast<BaseTy>(alias.getInnerType());
  }

  // Otherwise, it should fail. `cast` should cause a better assertion failure,
  // so just use it.
  return cast<BaseTy>(type);
}

template <typename BaseTy>
BaseTy type_dyn_cast(Type type) { // NOLINT(readability-identifier-naming)
  if (type_isa<BaseTy>(type))
    return type_cast<BaseTy>(type);
  return {};
}

template <typename BaseTy>
BaseTy
type_dyn_cast_or_null(Type type) { // NOLINT(readability-identifier-naming)
  if (type_isa_and_nonnull<BaseTy>(type))
    return type_cast<BaseTy>(type);
  return {};
}

//===--------------------------------------------------------------------===//
// Type alias aware TypeSwitch.
//===--------------------------------------------------------------------===//

/// This class implements the same functionality as TypeSwitch except that
/// it uses firrtl::type_dyn_cast for dynamic cast. llvm::TypeSwitch is not
/// customizable so this class currently duplicates the code.
template <typename T, typename ResultT = void>
class FIRRTLTypeSwitch
    : public llvm::detail::TypeSwitchBase<FIRRTLTypeSwitch<T, ResultT>, T> {
public:
  using BaseT = llvm::detail::TypeSwitchBase<FIRRTLTypeSwitch<T, ResultT>, T>;
  using BaseT::BaseT;
  using BaseT::Case;
  FIRRTLTypeSwitch(FIRRTLTypeSwitch &&other) = default;

  /// Add a case on the given type.
  template <typename CaseT, typename CallableT>
  FIRRTLTypeSwitch<T, ResultT> &
  Case(CallableT &&caseFn) { // NOLINT(readability-identifier-naming)
    if (result)
      return *this;

    // Check to see if CaseT applies to 'value'. Use `type_dyn_cast` here.
    if (auto caseValue = circt::firrtl::type_dyn_cast<CaseT>(this->value))
      result.emplace(caseFn(caseValue));
    return *this;
  }

  /// As a default, invoke the given callable within the root value.
  template <typename CallableT>
  [[nodiscard]] ResultT
  Default(CallableT &&defaultFn) { // NOLINT(readability-identifier-naming)
    if (result)
      return std::move(*result);
    return defaultFn(this->value);
  }

  /// As a default, return the given value.
  [[nodiscard]] ResultT
  Default(ResultT defaultResult) { // NOLINT(readability-identifier-naming)
    if (result)
      return std::move(*result);
    return defaultResult;
  }

  [[nodiscard]] operator ResultT() {
    assert(result && "Fell off the end of a type-switch");
    return std::move(*result);
  }

private:
  /// The pointer to the result of this switch statement, once known,
  /// null before that.
  std::optional<ResultT> result;
};

/// Specialization of FIRRTLTypeSwitch for void returning callables.
template <typename T>
class FIRRTLTypeSwitch<T, void>
    : public llvm::detail::TypeSwitchBase<FIRRTLTypeSwitch<T, void>, T> {
public:
  using BaseT = llvm::detail::TypeSwitchBase<FIRRTLTypeSwitch<T, void>, T>;
  using BaseT::BaseT;
  using BaseT::Case;
  FIRRTLTypeSwitch(FIRRTLTypeSwitch &&other) = default;

  /// Add a case on the given type.
  template <typename CaseT, typename CallableT>
  FIRRTLTypeSwitch<T, void> &
  Case(CallableT &&caseFn) { // NOLINT(readability-identifier-naming)
    if (foundMatch)
      return *this;

    // Check to see if any of the types apply to 'value'.
    if (auto caseValue = circt::firrtl::type_dyn_cast<CaseT>(this->value)) {
      caseFn(caseValue);
      foundMatch = true;
    }
    return *this;
  }

  /// As a default, invoke the given callable within the root value.
  template <typename CallableT>
  void Default(CallableT &&defaultFn) { // NOLINT(readability-identifier-naming)
    if (!foundMatch)
      defaultFn(this->value);
  }

private:
  /// A flag detailing if we have already found a match.
  bool foundMatch = false;
};

template <typename BaseTy>
class BaseTypeAliasOr
    : public ::mlir::Type::TypeBase<BaseTypeAliasOr<BaseTy>,
                                    firrtl::FIRRTLBaseType,
                                    detail::FIRRTLBaseTypeStorage> {

public:
  using mlir::Type::TypeBase<BaseTypeAliasOr<BaseTy>, firrtl::FIRRTLBaseType,
                             detail::FIRRTLBaseTypeStorage>::Base::Base;
  // Support LLVM isa/cast/dyn_cast to BaseTy.
  static bool classof(Type other) { return type_isa<BaseTy>(other); }

  // Support C++ implicit conversions to BaseTy.
  operator BaseTy() const { return circt::firrtl::type_cast<BaseTy>(*this); }

  BaseTy base() const { return circt::firrtl::type_cast<BaseTy>(*this); }
};

} // namespace firrtl
} // namespace circt

//===--------------------------------------------------------------------===//
// Subelement Visitors
//===--------------------------------------------------------------------===//

/// Allow walking and replacing the subelements of a ClassElement.
template <>
struct mlir::AttrTypeSubElementHandler<circt::firrtl::ClassElement> {
  using ClassElement = circt::firrtl::ClassElement;

  static void walk(ClassElement param,
                   AttrTypeImmediateSubElementWalker &walker) {
    walker.walk(param.name);
    walker.walk(param.type);
  }
  static ClassElement replace(ClassElement param,
                              AttrSubElementReplacements &attrRepls,
                              TypeSubElementReplacements &typeRepls) {
    return ClassElement(cast<StringAttr>(attrRepls.take_front(1)[0]),
                        typeRepls.take_front(1)[0], param.direction);
  }
};

/// Allow walking and replacing the subelements of a BundleElement.
template <>
struct mlir::AttrTypeSubElementHandler<
    circt::firrtl::BundleType::BundleElement> {
  using BundleElement = circt::firrtl::BundleType::BundleElement;

  static void walk(const BundleElement &param,
                   AttrTypeImmediateSubElementWalker &walker) {
    walker.walk(param.name);
    walker.walk(param.type);
  }
  static BundleElement replace(const BundleElement &param,
                               AttrSubElementReplacements &attrRepls,
                               TypeSubElementReplacements &typeRepls) {
    return BundleElement(
        cast<StringAttr>(attrRepls.take_front(1)[0]), param.isFlip,
        cast<circt::firrtl::FIRRTLBaseType>(typeRepls.take_front(1)[0]));
  }
};

/// Allow walking and replacing the subelements of an OpenBundleElement.
template <>
struct mlir::AttrTypeSubElementHandler<
    circt::firrtl::OpenBundleType::BundleElement> {
  using BundleElement = circt::firrtl::OpenBundleType::BundleElement;

  static void walk(const BundleElement &param,
                   AttrTypeImmediateSubElementWalker &walker) {
    walker.walk(param.name);
    walker.walk(param.type);
  }
  static BundleElement replace(const BundleElement &param,
                               AttrSubElementReplacements &attrRepls,
                               TypeSubElementReplacements &typeRepls) {
    return BundleElement(
        cast<StringAttr>(attrRepls.take_front(1)[0]), param.isFlip,
        cast<circt::firrtl::FIRRTLType>(typeRepls.take_front(1)[0]));
  }
};

/// Allow walking and replacing the subelements of an EnumElement.
template <>
struct mlir::AttrTypeSubElementHandler<circt::firrtl::FEnumType::EnumElement> {
  using EnumElement = circt::firrtl::FEnumType::EnumElement;

  static void walk(const EnumElement &param,
                   AttrTypeImmediateSubElementWalker &walker) {
    walker.walk(param.name);
    walker.walk(param.value);
    walker.walk(param.type);
  }
  static EnumElement replace(const EnumElement &param,
                             AttrSubElementReplacements &attrRepls,
                             TypeSubElementReplacements &typeRepls) {
    auto attrs = attrRepls.take_front(2);
    return EnumElement(
        cast<StringAttr>(attrs[0]), cast<IntegerAttr>(attrs[1]),
        cast<circt::firrtl::FIRRTLBaseType>(typeRepls.take_front(1)[0]));
  }
};

#endif // CIRCT_DIALECT_FIRRTL_TYPES_H
