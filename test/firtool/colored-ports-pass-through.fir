; RUN: firtool %s -verilog --lowering-options=locationInfoStyle=none -disable-all-randomization | FileCheck %s

; EXPERIMENTAL.  Mid only forwards its colored ports to Dut's, so it hands
; Dut's input up and defines its output from Dut's, and keeps no collateral of
; its own: Top's claim reaches Dut's target, and Top's read Dut's value.

; CHECK-LABEL: module Dut_Test();
; CHECK-NEXT:    wire ovr_target;
; CHECK-NOT:   module Mid_Test
; CHECK-LABEL: module Top_Test();
; CHECK:         assign Top.mid.dut.test.ovr_target = mid_ovr_Test;
; CHECK-NEXT:    assign mid_ovr_Test = |(Top.mid.dut.d[7:2]);

FIRRTL version 7.0.0
circuit Top:
  layer Test, bind:

  module Dut:
    input clock : Clock
    input en : UInt<1>
    input d : UInt<8>
    output q : UInt<8>
    output st : UInt<8> color Test
    input ovr : UInt<1> color Test
    connect q, d
    connect st, d
    layerblock Test:
      printf(clock, en, "ovr=%d d=%d", ovr, d)

  module Mid:
    input clock : Clock
    input en : UInt<1>
    input d : UInt<8>
    output q : UInt<8>
    output st : UInt<8> color Test
    input ovr : UInt<1> color Test
    inst dut of Dut
    connect dut.clock, clock
    connect dut.en, en
    connect dut.d, d
    connect q, dut.q
    connect st, dut.st
    connect dut.ovr, ovr

  public module Top:
    input clock : Clock
    input en : UInt<1>
    input d : UInt<8>
    output q : UInt<8>
    inst mid of Mid
    connect mid.clock, clock
    connect mid.en, en
    connect mid.d, d
    connect q, mid.q
    layerblock Test:
      connect mid.ovr, gt(mid.st, UInt<8>(3))
