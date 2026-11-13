; RUN: firtool %s -verilog -disable-all-randomization --lowering-options=locationInfoStyle=none | FileCheck %s --check-prefix=BIND
; RUN: firtool %s -verilog -disable-all-randomization --lowering-options=locationInfoStyle=none --enable-layers=DV | FileCheck %s --check-prefix=ENABLED
; RUN: firtool %s -verilog -disable-all-randomization --lowering-options=locationInfoStyle=none --disable-layers=DV | FileCheck %s --check-prefix=DISABLED
; RUN: firtool %s -verilog -disable-all-randomization --lowering-options=locationInfoStyle=none --preserve-aggregate=all | FileCheck %s --check-prefix=AGG

; EXPERIMENTAL.  Aggregate ports with colored and uncolored leaves.  The
; uncolored leaves stay real ports in every build; the colored ones exist where
; their color does.  `io` has flipped fields, so it is split into ground ports
; before its colors are lowered.  `jo` and `ko` are passive, so with
; --preserve-aggregate they stay whole, and their colored leaves are lowered
; one by one.

; BIND-LABEL:  module Child_DV();
; BIND-NEXT:     wire [7:0] jo_b_target;
; BIND-NEXT:     wire [7:0] ko_b_value = jo_b_target;
; BIND-NEXT:     wire [7:0] io_y_target;
; BIND:          wire [7:0] io_z_value = r_DV;
; BIND:          r_DV <= io_y_target;
; BIND-LABEL:  module Child(
; BIND-NEXT:     input        clock,
; BIND-NEXT:     input  [7:0] io_x,
; BIND-NEXT:     output [7:0] io_w,
; BIND-NEXT:     input  [7:0] jo_a,
; BIND-NEXT:     output [7:0] ko_a
; BIND-NEXT:   );
; BIND-LABEL:  module Top_DV();
; BIND-NEXT:     assign Top.c.dV.io_y_target = ~Top.v;
; BIND-NEXT:     assign Top.c.dV.jo_b_target = Top.v;
; BIND:          $fwrite(32'h80000002, "z = %d b = %d\n", Top.c.dV.io_z_value,
; BIND-NEXT:             Top.c.dV.ko_b_value);

; ENABLED-LABEL: module Child(
; ENABLED-NEXT:    input        clock,
; ENABLED-NEXT:    input  [7:0] io_x,
; ENABLED-NEXT:                 io_y,
; ENABLED-NEXT:    output [7:0] io_z,
; ENABLED-NEXT:                 io_w,
; ENABLED-NEXT:    input  [7:0] jo_a,
; ENABLED-NEXT:                 jo_b,
; ENABLED-NEXT:    output [7:0] ko_a,
; ENABLED-NEXT:                 ko_b
; ENABLED-NEXT:  );
; ENABLED-LABEL: module Top(
; ENABLED:         $fwrite(32'h80000002, "z = %d b = %d\n", _c_io_z, _c_ko_b);
; ENABLED:         .io_y  (~v),
; ENABLED-NEXT:    .io_z  (_c_io_z),
; ENABLED:         .jo_b  (v),
; ENABLED-NEXT:    .ko_a  (_c_ko_a),
; ENABLED-NEXT:    .ko_b  (_c_ko_b)

; DISABLED-LABEL: module Child(
; DISABLED-NEXT:    input  [7:0] io_x,
; DISABLED-NEXT:    output [7:0] io_w,
; DISABLED-NEXT:    input  [7:0] jo_a,
; DISABLED-NEXT:    output [7:0] ko_a
; DISABLED-NEXT:  );
; DISABLED-LABEL: module Top(
; DISABLED-NOT:     $fwrite

; AGG-LABEL:   module Child_DV();
; AGG-NEXT:      wire [7:0] jo_b_target;
; AGG-NEXT:      wire [7:0] ko_b_value = jo_b_target;
; AGG-LABEL:   module Child(
; AGG:           input  struct packed {logic [7:0] a; } jo,
; AGG-NEXT:      output struct packed {logic [7:0] a; } ko
; AGG:           assign ko = jo;
; AGG-LABEL:   module Top_DV();
; AGG:           assign Top.c.dV.jo_b_target = Top.v;
; AGG:           Top.c.dV.ko_b_value);

FIRRTL version 7.0.0
circuit Top :
  layer DV, bind:
  module Child :
    input clock : Clock
    input io : { x : UInt<8>, y : UInt<8> color DV, flip z : UInt<8> color DV, flip w : UInt<8> }
    input jo : { a : UInt<8>, b : UInt<8> color DV }
    output ko : { a : UInt<8>, b : UInt<8> color DV }
    reg r : UInt<8> color DV, clock
    connect r, io.y
    connect io.z, r
    connect io.w, io.x
    connect ko, jo

  public module Top :
    input clock : Clock
    input v : UInt<8>
    output base : UInt<8>
    inst c of Child
    connect c.clock, clock
    connect c.io.x, v
    connect c.io.y, not(v)
    connect c.jo.a, v
    connect c.jo.b, v
    connect base, xor(c.io.w, c.ko.a)
    layerblock DV :
      printf(clock, UInt<1>(1), "z = %d b = %d\n", c.io.z, c.ko.b)
