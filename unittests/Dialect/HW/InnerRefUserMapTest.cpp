//===- InnerRefUserMapTest.cpp - InnerRefUserMap tests --------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "circt/Dialect/HW/InnerRefUserMap.h"
#include "circt/Dialect/HW/HWDialect.h"
#include "circt/Dialect/HW/HWOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "gtest/gtest.h"

using namespace mlir;
using namespace circt;
using namespace hw;

namespace {

/// A design with references held by: the root itself, hierpaths, an
/// instance-free module attribute, an unregistered op, a result type, and a
/// dangling holder.
/// Module @A defines an op symbol, a port symbol and a field symbol.
const char *design = R"mlir(
module attributes {test.root = #hw.innerNameRef<@A::@w>} {
  hw.hierpath @nla [@Top::@inst, @A::@w]
  hw.hierpath @nlaPort [@Top::@inst, @A::@p]
  hw.hierpath @nlaField [@Top::@inst, @A::@f]
  hw.module @A(in %in: i1 {hw.exportPort = #hw<innerSym@p>}) {
    %w = hw.wire %in sym @w : i1
    %c = hw.struct_create (%in, %in) : !hw.struct<a: i1, b: i1>
    %s = hw.wire %c sym [<@f,1,public>, <@g,2,public>] : !hw.struct<a: i1, b: i1>
    hw.output
  }
  hw.module @Top(in %in: i1) attributes {test.refs = [#hw.innerNameRef<@A::@w>, #hw.innerNameRef<@Top::@inst>]} {
    hw.instance "inst" sym @inst @A(in: %in: i1) -> ()
    "test.holder"() {ref = #hw.innerNameRef<@A::@w>, dict = {nested = [#hw.innerNameRef<@A::@g>]}} : () -> ()
    %t = "test.typed"() : () -> tensor<1xi1, #hw.innerNameRef<@A::@f>>
    "test.dangling"() {ref = #hw.innerNameRef<@A::@nope>, bad = #hw.innerNameRef<@nla::@x>} : () -> ()
    hw.output
  }
}
)mlir";

class InnerRefUserMapTest : public ::testing::Test {
protected:
  void SetUp() override {
    context.loadDialect<HWDialect>();
    context.allowUnregisteredDialects();
    module = parseSourceString<ModuleOp>(design, &context);
    ASSERT_TRUE(module);
    symbolTable = std::make_unique<SymbolTable>(*module);
    modA = cast<HWModuleOp>(symbolTable->lookup("A"));
    modTop = cast<HWModuleOp>(symbolTable->lookup("Top"));
    for (auto &op : *modA.getBodyBlock())
      if (auto wire = dyn_cast<WireOp>(op))
        (wire.getInnerSymAttr().getSymName() ? wireW : wireS) = wire;
    for (auto &op : *modTop.getBodyBlock()) {
      auto name = op.getName().getStringRef();
      if (name == "test.holder")
        holder = &op;
      else if (name == "test.typed")
        typed = &op;
      else if (name == "test.dangling")
        dangling = &op;
      else if (auto inst = dyn_cast<InstanceOp>(op))
        instance = inst;
    }
    ASSERT_TRUE(wireW && wireS && holder && typed && dangling && instance);
  }

  InnerRefAttr ref(StringRef mod, StringRef name) {
    return InnerRefAttr::get(StringAttr::get(&context, mod),
                             StringAttr::get(&context, name));
  }

  Operation *path(StringRef name) { return symbolTable->lookup(name); }

  /// Return the messages of all diagnostics emitted while running `fn`.
  std::vector<std::string> diagnose(llvm::function_ref<void()> fn) {
    std::vector<std::string> messages;
    ScopedDiagnosticHandler handler(&context, [&](Diagnostic &diag) {
      messages.push_back(diag.str());
      return success();
    });
    fn();
    return messages;
  }

  MLIRContext context;
  OwningOpRef<ModuleOp> module;
  std::unique_ptr<SymbolTable> symbolTable;
  HWModuleOp modA, modTop;
  WireOp wireW, wireS;
  InstanceOp instance;
  Operation *holder = nullptr, *typed = nullptr, *dangling = nullptr;
};

using Users = std::vector<Operation *>;

static Users users(ArrayRef<Operation *> ops) {
  return Users(ops.begin(), ops.end());
}

static Users sorted(ArrayRef<Operation *> ops) {
  auto result = users(ops);
  llvm::sort(result);
  return result;
}

//===----------------------------------------------------------------------===//
// Queries
//===----------------------------------------------------------------------===//

TEST_F(InnerRefUserMapTest, Queries) {
  InnerRefUserMap map(*module);
  ASSERT_TRUE(succeeded(map.verify()));

  // Users in pre-order: the root first, then nested operations.
  EXPECT_EQ(users(map.getUsers(ref("A", "w"))),
            (Users{*module, path("nla"), modTop, holder}));
  EXPECT_EQ(users(map.getUsers(ref("A", "p"))), (Users{path("nlaPort")}));
  EXPECT_EQ(users(map.getUsers(ref("A", "f"))),
            (Users{path("nlaField"), typed}));
  EXPECT_EQ(users(map.getUsers(ref("A", "g"))), (Users{holder}));
  EXPECT_EQ(users(map.getUsers(ref("Top", "inst"))),
            (Users{path("nla"), path("nlaPort"), path("nlaField"), modTop}));
  EXPECT_TRUE(map.useEmpty(ref("A", "unused")));
  EXPECT_FALSE(map.useEmpty(ref("A", "nope")));

  // The module index lists every key into a module, in first-seen order.
  auto intoA = map.getRefsInto(modA);
  EXPECT_EQ(
      std::vector<InnerRefAttr>(intoA.begin(), intoA.end()),
      (std::vector<InnerRefAttr>{ref("A", "w"), ref("A", "p"), ref("A", "f"),
                                 ref("A", "g"), ref("A", "nope")}));
  EXPECT_EQ(map.getRefsInto(StringAttr::get(&context, "Nowhere")).size(), 0u);
  auto modules = map.getReferencedModules();
  ASSERT_EQ(modules.size(), 3u);
  EXPECT_EQ(modules[0].getValue(), "A");
  EXPECT_EQ(modules[1].getValue(), "Top");
  EXPECT_EQ(modules[2].getValue(), "nla");

  // The user index lists what each user holds itself.
  auto held = map.getRefsHeldBy(holder);
  EXPECT_EQ(std::vector<InnerRefAttr>(held.begin(), held.end()),
            (std::vector<InnerRefAttr>{ref("A", "g"), ref("A", "w")}));
  EXPECT_TRUE(map.getRefsHeldBy(modA).empty());
  EXPECT_TRUE(map.getRefsHeldBy(wireW).empty());

  EXPECT_EQ(map.getNumRefs(), 7u);
  EXPECT_EQ(map.getNumUsers(), 8u);
}

TEST_F(InnerRefUserMapTest, Targets) {
  InnerRefUserMap map(*module);

  // An operation target.
  InnerSymTarget opTarget(wireW);
  EXPECT_EQ(InnerRefUserMap::getInnerRefFor(opTarget), ref("A", "w"));
  EXPECT_EQ(users(map.getUsers(opTarget)),
            (Users{*module, path("nla"), modTop, holder}));

  // A port target is defined on the module itself.
  InnerSymTarget portTarget(0, modA);
  EXPECT_EQ(InnerRefUserMap::getInnerRefFor(portTarget), ref("A", "p"));
  EXPECT_EQ(users(map.getUsers(portTarget)), (Users{path("nlaPort")}));

  // Field targets.
  InnerSymTarget fieldTarget(wireS, 1);
  EXPECT_EQ(InnerRefUserMap::getInnerRefFor(fieldTarget), ref("A", "f"));
  EXPECT_EQ(users(map.getUsers(fieldTarget)), (Users{path("nlaField"), typed}));
  EXPECT_FALSE(map.useEmpty(InnerSymTarget(wireS, 2)));

  // A target without a symbol has no reference and no users.
  InnerSymTarget noSym(wireS, 0);
  EXPECT_FALSE(InnerRefUserMap::getInnerRefFor(noSym));
  EXPECT_TRUE(map.useEmpty(noSym));

  // Every field symbol on one operation.
  EXPECT_EQ(users(map.getUsersOfAnySymbolOn(wireS)),
            (Users{path("nlaField"), typed, holder}));
  EXPECT_TRUE(map.getUsersOfAnySymbolOn(holder).empty());
}

TEST_F(InnerRefUserMapTest, DanglingRefs) {
  InnerRefUserMap map(*module);
  InnerSymbolTableCollection innerSymTables;
  InnerRefNamespace ns{*symbolTable, innerSymTables};

  // A missing inner symbol, and a module half naming a non-module symbol.
  auto danglingRefs = map.getDanglingRefs(ns);
  EXPECT_EQ(std::vector<InnerRefAttr>(danglingRefs.begin(), danglingRefs.end()),
            (std::vector<InnerRefAttr>{ref("A", "nope"), ref("nla", "x")}));
  EXPECT_EQ(users(map.getUsers(ref("nla", "x"))), (Users{dangling}));
}

TEST_F(InnerRefUserMapTest, CollectUsesPreOrder) {
  auto uses = collectInnerRefUses(*module);
  ASSERT_FALSE(uses.empty());
  EXPECT_EQ(uses.front().user, module->getOperation());
  // A user's refs are contiguous and each (user, ref) pair appears once.
  DenseSet<std::pair<Operation *, Attribute>> seen;
  for (auto use : uses)
    EXPECT_TRUE(seen.insert({use.user, use.ref}).second);
  EXPECT_EQ(uses.size(), 14u);
}

TEST(InnerRefUserMapThreadingTest, CollectIsIndependentOfThreading) {
  MLIRContext context;
  context.loadDialect<HWDialect>();
  context.allowUnregisteredDialects();

  // Many modules, each holding references into its neighbours.
  std::string source = "module {\n";
  for (int i = 0; i < 64; ++i) {
    source += "hw.module @M" + std::to_string(i) +
              "(in %in: i1) attributes {test.ref = #hw.innerNameRef<@M" +
              std::to_string((i + 1) % 64) + "::@w>} {\n";
    source += "  %w = hw.wire %in sym @w : i1\n";
    source += "  \"test.holder\"() {ref = #hw.innerNameRef<@M" +
              std::to_string((i + 63) % 64) + "::@w>} : () -> ()\n";
    source += "}\n";
  }
  source += "}\n";
  auto module = parseSourceString<ModuleOp>(source, &context);
  ASSERT_TRUE(module);

  auto collect = [&] {
    std::vector<std::pair<Operation *, Attribute>> result;
    for (auto use : collectInnerRefUses(*module))
      result.push_back({use.user, use.ref});
    return result;
  };
  ASSERT_TRUE(context.isMultithreadingEnabled());
  auto threaded = collect();
  context.disableMultithreading();
  auto serial = collect();
  EXPECT_EQ(threaded.size(), 128u);
  EXPECT_EQ(threaded, serial);
}

//===----------------------------------------------------------------------===//
// Types
//===----------------------------------------------------------------------===//

TEST_F(InnerRefUserMapTest, TypesAreOptional) {
  InnerRefUserMap withTypes(*module);
  InnerRefUserMap withoutTypes(*module, /*walkTypes=*/false);
  EXPECT_TRUE(withTypes.walksTypes());
  EXPECT_FALSE(withoutTypes.walksTypes());
  EXPECT_EQ(users(withTypes.getUsers(ref("A", "f"))),
            (Users{path("nlaField"), typed}));
  EXPECT_EQ(users(withoutTypes.getUsers(ref("A", "f"))),
            (Users{path("nlaField")}));
  EXPECT_TRUE(succeeded(withoutTypes.verify()));
}

TEST(InnerRefUserMapTypesTest, BlockArgumentsBelongToRegionOwner) {
  MLIRContext context;
  context.loadDialect<HWDialect>();
  context.allowUnregisteredDialects();
  auto module = parseSourceString<ModuleOp>(R"mlir(
    "test.outer"() ({
      "test.inner"() ({
      ^bb0(%arg: tensor<1xi1, #hw.innerNameRef<@A::@x>>):
        "test.end"() : () -> ()
      }) : () -> ()
    }) : () -> ()
  )mlir",
                                            &context);
  ASSERT_TRUE(module);
  auto &outer = module->getBody()->front();
  auto &inner = outer.getRegion(0).front().front();
  auto x = InnerRefAttr::get(StringAttr::get(&context, "A"),
                             StringAttr::get(&context, "x"));
  auto y = InnerRefAttr::get(StringAttr::get(&context, "A"),
                             StringAttr::get(&context, "y"));

  InnerRefUserMap map(*module);
  EXPECT_EQ(users(map.getUsers(x)), (Users{&inner}));

  // Rewriting reaches the block argument through its owner.
  map.replaceAllUsesWith(x, y);
  EXPECT_TRUE(succeeded(map.verify()));
  EXPECT_EQ(users(map.getUsers(y)), (Users{&inner}));
  auto argType = cast<RankedTensorType>(
      inner.getRegion(0).front().getArgument(0).getType());
  EXPECT_EQ(argType.getEncoding(), y);
}

//===----------------------------------------------------------------------===//
// Replacement
//===----------------------------------------------------------------------===//

TEST_F(InnerRefUserMapTest, ReplaceAllUsesWith) {
  InnerRefUserMap map(*module);
  auto from = ref("A", "w");
  auto to = ref("A", "w2");
  map.replaceAllUsesWith(from, to);
  ASSERT_TRUE(succeeded(map.verify()));

  EXPECT_TRUE(map.useEmpty(from));
  EXPECT_EQ(users(map.getUsers(to)),
            (Users{*module, path("nla"), modTop, holder}));

  // The IR itself was rewritten.
  auto namepath = cast<HierPathOp>(path("nla")).getNamepath();
  EXPECT_EQ(namepath[1], to);
  EXPECT_EQ((*module)->getAttr("test.root"), to);
  EXPECT_EQ(holder->getAttr("ref"), to);

  // Untouched keys keep their users.
  EXPECT_EQ(users(map.getUsers(ref("A", "f"))),
            (Users{path("nlaField"), typed}));

  // Replacing with itself does nothing.
  map.replaceAllUsesWith(to, to);
  ASSERT_TRUE(succeeded(map.verify()));
}

TEST_F(InnerRefUserMapTest, ReplaceIntoTypes) {
  InnerRefUserMap map(*module);
  map.replaceAllUsesWith(ref("A", "f"), ref("A", "f2"));
  ASSERT_TRUE(succeeded(map.verify()));
  auto type = cast<RankedTensorType>(typed->getResult(0).getType());
  EXPECT_EQ(type.getEncoding(), ref("A", "f2"));
  EXPECT_EQ(users(map.getUsers(ref("A", "f2"))),
            (Users{path("nlaField"), typed}));
}

TEST_F(InnerRefUserMapTest, BatchReplaceIsSimultaneous) {
  InnerRefUserMap map(*module);
  auto w = ref("A", "w"), f = ref("A", "f"), g = ref("A", "g");
  // Swap w and f, and chain g -> w: holders of g end up with w, not f.
  map.replaceAllUsesWith({{w, f}, {f, w}, {g, w}});
  ASSERT_TRUE(succeeded(map.verify()));

  EXPECT_EQ(cast<HierPathOp>(path("nla")).getNamepath()[1], f);
  EXPECT_EQ(cast<HierPathOp>(path("nlaField")).getNamepath()[1], w);
  auto nested =
      holder->getAttrOfType<DictionaryAttr>("dict").getAs<ArrayAttr>("nested");
  EXPECT_EQ(nested[0], w);
  EXPECT_EQ(holder->getAttr("ref"), f);
  EXPECT_TRUE(map.useEmpty(g));
}

TEST_F(InnerRefUserMapTest, BatchReplaceMergesIntoExistingKey) {
  InnerRefUserMap map(*module);
  map.replaceAllUsesWith({{ref("A", "g"), ref("A", "w")}});
  ASSERT_TRUE(succeeded(map.verify()));
  // The holder already held w; it is recorded once.
  EXPECT_EQ(users(map.getUsers(ref("A", "w"))),
            (Users{*module, path("nla"), modTop, holder}));
  auto held = map.getRefsHeldBy(holder);
  EXPECT_EQ(held.size(), 1u);
}

//===----------------------------------------------------------------------===//
// Notifications
//===----------------------------------------------------------------------===//

TEST_F(InnerRefUserMapTest, NotifyOpInserted) {
  InnerRefUserMap map(*module);
  OpBuilder builder(holder);
  builder.setInsertionPointAfter(holder);
  auto *clone = builder.clone(*holder);

  // An unreported insertion is detected.
  auto messages = diagnose([&] { EXPECT_TRUE(failed(map.verify())); });
  ASSERT_EQ(messages.size(), 1u);
  EXPECT_NE(messages[0].find("not recorded as a user"), std::string::npos);

  map.notifyOpInserted(clone);
  ASSERT_TRUE(succeeded(map.verify()));
  EXPECT_EQ(users(map.getUsers(ref("A", "g"))), (Users{holder, clone}));

  // Reporting twice is harmless.
  map.notifyOpInserted(clone);
  ASSERT_TRUE(succeeded(map.verify()));

  // Inserting a whole module indexes everything nested in it.
  builder.setInsertionPointAfter(modTop);
  auto modClone = cast<HWModuleOp>(builder.clone(*modTop));
  modClone.setSymNameAttr(StringAttr::get(&context, "TopClone"));
  map.notifyOpInserted(modClone);
  ASSERT_TRUE(succeeded(map.verify()));
  EXPECT_EQ(map.getUsers(ref("A", "g")).size(), 4u);
}

TEST_F(InnerRefUserMapTest, NotifyOpErased) {
  InnerRefUserMap map(*module);
  map.notifyOpErased(holder);
  holder->erase();
  ASSERT_TRUE(succeeded(map.verify()));
  EXPECT_TRUE(map.useEmpty(ref("A", "g")));
  EXPECT_EQ(users(map.getUsers(ref("A", "w"))),
            (Users{*module, path("nla"), modTop}));

  // Erasing a module forgets the users nested in it.
  map.notifyOpErased(modTop);
  modTop->erase();
  ASSERT_TRUE(succeeded(map.verify()));
  EXPECT_TRUE(map.useEmpty(ref("A", "nope")));
  EXPECT_TRUE(map.getRefsInto(StringAttr::get(&context, "nla")).empty());
}

TEST_F(InnerRefUserMapTest, NotifyOpModified) {
  InnerRefUserMap map(*module);
  holder->setAttr("ref", ref("A", "p"));

  auto messages = diagnose([&] { EXPECT_TRUE(failed(map.verify())); });
  ASSERT_EQ(messages.size(), 1u);

  map.notifyOpModified(holder);
  ASSERT_TRUE(succeeded(map.verify()));
  EXPECT_EQ(users(map.getUsers(ref("A", "p"))),
            (Users{path("nlaPort"), holder}));
  // The holder stays in place under the key it still holds.
  EXPECT_EQ(users(map.getUsers(ref("A", "g"))), (Users{holder}));

  // Dropping every reference from a user forgets it.
  holder->removeAttr("ref");
  holder->removeAttr("dict");
  map.notifyOpModified(holder);
  ASSERT_TRUE(succeeded(map.verify()));
  EXPECT_TRUE(map.getRefsHeldBy(holder).empty());
}

TEST_F(InnerRefUserMapTest, NotifyModuleRenamedRetargets) {
  InnerRefUserMap map(*module);
  // Retarget everything into Top to A; Top::@inst merges with nothing, but
  // every holder changes.
  map.notifyModuleRenamed(StringAttr::get(&context, "Top"),
                          StringAttr::get(&context, "A"));
  ASSERT_TRUE(succeeded(map.verify()));
  EXPECT_TRUE(map.getRefsInto(modTop).empty());
  EXPECT_EQ(users(map.getUsers(ref("A", "inst"))),
            (Users{path("nla"), path("nlaPort"), path("nlaField"), modTop}));
}

//===----------------------------------------------------------------------===//
// Composition with SymbolUserMap
//===----------------------------------------------------------------------===//

TEST_F(InnerRefUserMapTest, SymbolUserMapSeesInnerRefHolders) {
  SymbolTableCollection tables;
  SymbolUserMap symbolUsers(tables, *module);
  // Holders of an InnerRefAttr use the module symbol, including holders nested
  // in an IsolatedFromAbove module.
  auto aUsers = users(symbolUsers.getUsers(modA));
  for (Operation *op :
       {path("nla"), path("nlaPort"), path("nlaField"), modTop.getOperation(),
        holder, dangling, instance.getOperation()})
    EXPECT_TRUE(llvm::is_contained(aUsers, op));
  // The symbol table op's own attributes are outside its scope, and types are
  // never searched.
  EXPECT_FALSE(llvm::is_contained(aUsers, module->getOperation()));
  EXPECT_FALSE(llvm::is_contained(aUsers, typed));
}

TEST_F(InnerRefUserMapTest, SymbolUserMapReplaceAfterRenameDoesNothing) {
  SymbolTableCollection tables;
  SymbolUserMap symbolUsers(tables, *module);
  auto newName = StringAttr::get(&context, "A2");

  // Rename the definition first: the users are searched for the new name.
  auto &table = tables.getSymbolTable(*module);
  table.remove(modA);
  SymbolTable::setSymbolName(modA, newName);
  table.insert(modA);
  symbolUsers.replaceAllUsesWith(modA, newName);

  EXPECT_EQ(cast<HierPathOp>(path("nla")).getNamepath()[1], ref("A", "w"));
  EXPECT_EQ(holder->getAttr("ref"), ref("A", "w"));
  EXPECT_EQ(instance.getModuleName(), "A");
  EXPECT_FALSE(symbolUsers.getUsers(modA).empty());
}

TEST_F(InnerRefUserMapTest, SymbolUserMapReplaceBeforeRenameLosesUsers) {
  SymbolTableCollection tables;
  SymbolUserMap symbolUsers(tables, *module);
  auto newName = StringAttr::get(&context, "A2");
  ASSERT_FALSE(symbolUsers.getUsers(modA).empty());

  // Rewrite the users before the definition: the attribute-held module halves
  // are rewritten, but the users move to whatever the new name resolves to,
  // which is nothing.
  symbolUsers.replaceAllUsesWith(modA, newName);
  EXPECT_EQ(cast<HierPathOp>(path("nla")).getNamepath()[1], ref("A2", "w"));
  EXPECT_EQ(holder->getAttr("ref"), ref("A2", "w"));
  EXPECT_TRUE(symbolUsers.getUsers(modA).empty());

  // The root's own attribute and the type are not rewritten.
  EXPECT_EQ((*module)->getAttr("test.root"), ref("A", "w"));
  EXPECT_EQ(cast<RankedTensorType>(typed->getResult(0).getType()).getEncoding(),
            ref("A", "f"));
}

TEST_F(InnerRefUserMapTest, RenameModule) {
  SymbolTableCollection tables;
  SymbolUserMap symbolUsers(tables, *module);
  InnerRefUserMap innerRefUsers(*module);
  auto symbolUsersBefore = users(symbolUsers.getUsers(modA));

  auto newName = StringAttr::get(&context, "A2");
  ASSERT_TRUE(succeeded(
      renameModule(modA, newName, tables, symbolUsers, innerRefUsers)));
  ASSERT_TRUE(succeeded(innerRefUsers.verify()));
  ASSERT_TRUE(succeeded(mlir::verify(*module)));

  // Every inner ref into the module was rewritten, wherever it is held.
  EXPECT_TRUE(
      innerRefUsers.getRefsInto(StringAttr::get(&context, "A")).empty());
  EXPECT_EQ((*module)->getAttr("test.root"), ref("A2", "w"));
  EXPECT_EQ(cast<RankedTensorType>(typed->getResult(0).getType()).getEncoding(),
            ref("A2", "f"));
  // Renamed users are re-recorded, so only the set of users is fixed.
  EXPECT_EQ(sorted(innerRefUsers.getUsers(ref("A2", "w"))),
            sorted({*module, path("nla"), modTop, holder}));

  // The symbol user map is keyed by the definition and still lists its users.
  EXPECT_EQ(users(symbolUsers.getUsers(modA)), symbolUsersBefore);
  EXPECT_EQ(instance.getModuleName(), "A2");

  // A name that is taken is refused without changes.
  EXPECT_TRUE(failed(renameModule(modA, StringAttr::get(&context, "Top"),
                                  tables, symbolUsers, innerRefUsers)));
  EXPECT_EQ(modA.getSymName(), "A2");
  ASSERT_TRUE(succeeded(innerRefUsers.verify()));
}

TEST_F(InnerRefUserMapTest, NotifyModuleRenamedAfterSymbolMachinery) {
  InnerRefUserMap innerRefUsers(*module);
  auto newName = StringAttr::get(&context, "A2");
  // A whole-scope rename through SymbolTable rewrites what it can reach, but
  // not the root's own attribute or the type.
  SymbolTable table(*module);
  ASSERT_TRUE(succeeded(table.rename(modA, newName)));
  EXPECT_EQ(cast<HierPathOp>(path("nla")).getNamepath()[1], ref("A2", "w"));
  EXPECT_EQ((*module)->getAttr("test.root"), ref("A", "w"));
  EXPECT_EQ(cast<RankedTensorType>(typed->getResult(0).getType()).getEncoding(),
            ref("A", "f"));

  innerRefUsers.notifyModuleRenamed(StringAttr::get(&context, "A"), newName);
  ASSERT_TRUE(succeeded(innerRefUsers.verify()));
  ASSERT_TRUE(succeeded(mlir::verify(*module)));
  EXPECT_EQ((*module)->getAttr("test.root"), ref("A2", "w"));
  EXPECT_EQ(cast<RankedTensorType>(typed->getResult(0).getType()).getEncoding(),
            ref("A2", "f"));
}

} // namespace
