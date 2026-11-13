; RUN: firtool %s -verilog --lowering-options=locationInfoStyle=none | FileCheck %s --check-prefix=BIND
; RUN: firtool %s -verilog --lowering-options=locationInfoStyle=none --enable-layers=A,A.B | FileCheck %s --check-prefix=ENABLE
; RUN: firtool %s -verilog --lowering-options=locationInfoStyle=none --enable-layers=A --disable-layers=A.B | FileCheck %s --check-prefix=PARTIAL
; RUN: firtool %s -verilog --lowering-options=locationInfoStyle=none --disable-layers=A | FileCheck %s --check-prefix=DISABLE

; EXPERIMENTAL.  Colored inputs of a bound layer and of an inline layer nested
; in it, one connected at module level and one in the parent layer's block.
; Each target exists where its color does: the nested one sits in the bound
; layer's collateral, under the nested layer's guard, and so does the
; connection that drives it.

; BIND-LABEL:  module Leaf_A();
; BIND-NEXT:     wire [7:0] cfg_target;
; BIND:          `ifdef layer$A$B
; BIND-NEXT:       wire [7:0] dcfg_target;
; BIND-LABEL:  module Leaf(
; BIND-NEXT:     input clock
; BIND-NEXT:   );
; BIND-LABEL:  module Top_A();
; BIND-NEXT:     assign Top.leaf.a.cfg_target = Top.v;
; BIND-NEXT:     `ifdef layer$A$B
; BIND-NEXT:       assign Top.leaf.a.dcfg_target = Top.u;

; ENABLE-LABEL: module Leaf(
; ENABLE-NEXT:    input       clock,
; ENABLE-NEXT:    input [7:0] cfg,
; ENABLE-NEXT:                dcfg
; ENABLE:         $fwrite(32'h80000002, "cfg=%d\n", cfg);
; ENABLE:         $fwrite(32'h80000002, "dcfg=%d\n", dcfg);
; ENABLE-LABEL: module Top(
; ENABLE:         .cfg   (v),
; ENABLE-NEXT:    .dcfg  (u)

; PARTIAL-LABEL: module Leaf(
; PARTIAL-NEXT:    input       clock,
; PARTIAL-NEXT:    input [7:0] cfg
; PARTIAL-NEXT:  );
; PARTIAL-NOT:     dcfg
; PARTIAL-LABEL: module Top(
; PARTIAL:         .cfg   (v)
; PARTIAL-NEXT:  );

; DISABLE-NOT:   module Leaf
; DISABLE-LABEL: module Top(
; DISABLE-NOT:     $fwrite
; DISABLE:       endmodule

FIRRTL version 7.0.0
circuit Top :
  layer A, bind:
    layer B, inline:

  module Leaf :
    input clock : Clock
    input cfg : UInt<8> color A
    input dcfg : UInt<8> color A.B
    layerblock A :
      printf(clock, UInt<1>(1), "cfg=%d\n", cfg)
      layerblock B :
        printf(clock, UInt<1>(1), "dcfg=%d\n", dcfg)

  public module Top :
    input clock : Clock
    input v : UInt<8>
    input u : UInt<8>
    inst leaf of Leaf
    connect leaf.clock, clock
    connect leaf.cfg, v
    layerblock A :
      connect leaf.dcfg, u
