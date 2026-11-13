; RUN: firtool %s -verilog -disable-all-randomization | FileCheck %s --check-prefix=BIND
; RUN: firtool %s -verilog -disable-all-randomization --disable-layers=DV | FileCheck %s --check-prefix=DISABLED
; RUN: firtool %s -verilog -disable-all-randomization --enable-layers=DV | FileCheck %s --check-prefix=ENABLED

; EXPERIMENTAL.  Colored ports, end to end.  Child takes a DV-colored input
; and produces a DV-colored output; Top drives the one and reads the other
; inside DV.  Under bind the input is a socket target in Child's collateral
; driven by a path from Top's, and the output is a path read into Top's:
; neither module has a DV port.  Disabled, nothing of DV remains.  Enabled,
; DV is in every build, so both are ordinary ports and the output is read
; through its port.

FIRRTL version 7.0.0
circuit Top :
  layer DV, bind:

  ; BIND-LABEL:  module Child_DV();
  ; BIND:          wire [7:0] i_target;
  ; BIND:          r_DV <= i_target;
  ; BIND-LABEL:  module Child(
  ; BIND-NOT:      i_target
  ; BIND:        endmodule
  ; BIND-LABEL:  module Top_DV();
  ; BIND-DAG:      assign Top.c.dV.i_target = Top.v;
  ; BIND-DAG:      $fwrite({{.*}}"seen = %d", Top.c.dV.{{.*}});
  ; BIND-LABEL:  module Top(

  ; DISABLED-NOT: DV
  ; DISABLED-NOT: i_target
  ; DISABLED-LABEL: module Child(
  ; DISABLED-NEXT:    input  [7:0] x,
  ; DISABLED-NEXT:    output [7:0] y
  ; DISABLED-NEXT:  );

  ; ENABLED-LABEL: module Child(
  ; ENABLED-NEXT:    input        clock,
  ; ENABLED-NEXT:    input  [7:0] x,
  ; ENABLED-NEXT:    output [7:0] y,
  ; ENABLED-NEXT:    input  [7:0] i,
  ; ENABLED-NEXT:    output [7:0] o
  ; ENABLED-NEXT:  );
  ; ENABLED:         assign o = r;
  ; ENABLED-LABEL: module Top(
  ; ENABLED-NOT:     Top.c
  ; ENABLED:         $fwrite({{.*}}"seen = %d", _c_o);
  ; ENABLED:         .i     (v),
  ; ENABLED-NEXT:    .o     (_c_o)
  module Child :
    input clock : Clock
    input x : UInt<8>
    output y : UInt<8>
    input i : UInt<8> color DV
    output o : UInt<8> color DV
    reg r : UInt<8> color DV, clock
    connect r, i
    connect o, r
    connect y, x

  public module Top :
    input clock : Clock
    input v : UInt<8>
    output base : UInt<8>
    inst c of Child
    connect c.clock, clock
    connect c.x, v
    connect base, c.y
    connect c.i, v
    layerblock DV :
      printf(clock, UInt<1>(1), "seen = %d", c.o)
