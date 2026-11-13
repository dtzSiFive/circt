; RUN: firtool %s -verilog --lowering-options=locationInfoStyle=none | FileCheck %s
; RUN: firtool %s -verilog --lowering-options=locationInfoStyle=none --inline-input-only-modules | FileCheck %s --check-prefix=INPUTONLY

; EXPERIMENTAL.  A module with a colored input, inlined into its parent.  The
; input's target and the connection that drives it both land in the parent's
; collateral.

; CHECK-LABEL: module Leaf2_Test();
; CHECK-NEXT:    wire [7:0] cfg_target;
; CHECK-LABEL: module Top_Test();
; CHECK-NEXT:    wire [7:0] leaf_cfg_target;
; CHECK:         assign Top.test.leaf_cfg_target = Top.v;
; CHECK-NEXT:    assign Top.leaf2.test.cfg_target = Top.w;

; Leaf2 has no hardware output, so the option inlines it too.
; INPUTONLY-DAG: wire [7:0] leaf_cfg_target;
; INPUTONLY-DAG: wire [7:0] leaf2_cfg_target;
; INPUTONLY-DAG: assign Top.test{{(_0)?}}.leaf_cfg_target = Top.v;
; INPUTONLY-DAG: assign Top.test{{(_0)?}}.leaf2_cfg_target = Top.w;

FIRRTL version 7.0.0
circuit Top: %[[{"class":"firrtl.passes.InlineAnnotation","target":"~Top|Leaf"}]]
  layer Test, bind:

  module Leaf:
    input clock : Clock
    input cfg : UInt<8> color Test
    output o : UInt<8>
    connect o, UInt<8>(3)
    layerblock Test:
      printf(clock, UInt<1>(1), "cfg = %d", cfg)

  module Leaf2:
    input clock : Clock
    input cfg : UInt<8> color Test
    layerblock Test:
      printf(clock, UInt<1>(1), "cfg2 = %d", cfg)

  public module Top:
    input clock : Clock
    input v : UInt<8>
    input w : UInt<8>
    output o : UInt<8>
    inst leaf of Leaf
    connect leaf.clock, clock
    connect o, leaf.o
    inst leaf2 of Leaf2
    connect leaf2.clock, clock
    connect leaf.cfg, v
    connect leaf2.cfg, w
