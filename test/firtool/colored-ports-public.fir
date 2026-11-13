; RUN: firtool %s -verilog -disable-all-randomization --lowering-options=locationInfoStyle=none | FileCheck %s --check-prefix=BIND
; RUN: firtool %s -verilog -disable-all-randomization --lowering-options=locationInfoStyle=none --enable-layers=DV | FileCheck %s --check-prefix=ENABLED
; RUN: firtool %s -verilog -disable-all-randomization --lowering-options=locationInfoStyle=none --disable-layers=DV | FileCheck %s --check-prefix=DISABLED

; EXPERIMENTAL.  A colored port on a public module exists where its color
; does, so the module's signature follows the layer configuration.  Bound,
; the ports are the probe and socket of the reference ABI, reached through
; macros; enabled, they are ordinary ports; disabled, they are gone.

; BIND-LABEL:  module Top_DV();
; BIND-NEXT:     wire [7:0] i_target;
; BIND:          r_DV <= i_target;
; BIND-LABEL:  module Top(
; BIND-NEXT:     input        clock,
; BIND-NEXT:     input  [7:0] x,
; BIND-NEXT:     output [7:0] y
; BIND-NEXT:   );
; BIND-LABEL:  FILE "ref_Top.sv"
; BIND:        `define ref_Top_i dV.i_target
; BIND:        `define ref_Top_o dV.o_value

; ENABLED-LABEL: module Top(
; ENABLED-NEXT:    input        clock,
; ENABLED-NEXT:    input  [7:0] x,
; ENABLED-NEXT:    output [7:0] y,
; ENABLED-NEXT:    input  [7:0] i,
; ENABLED-NEXT:    output [7:0] o
; ENABLED-NEXT:  );
; ENABLED:         r <= i;
; ENABLED:         assign o = r;

; DISABLED-LABEL: module Top(
; DISABLED-NEXT:    input        clock,
; DISABLED-NEXT:    input  [7:0] x,
; DISABLED-NEXT:    output [7:0] y
; DISABLED-NEXT:  );
; DISABLED-NOT:     r
; DISABLED:         assign y = x;

FIRRTL version 7.0.0
circuit Top :
  layer DV, bind:
  public module Top :
    input clock : Clock
    input x : UInt<8>
    output y : UInt<8>
    input i : UInt<8> color DV
    output o : UInt<8> color DV
    reg r : UInt<8> color DV, clock
    connect r, i
    connect o, r
    connect y, x
