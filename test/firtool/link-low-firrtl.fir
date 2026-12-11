; RUN: rm -rf %t && split-file %s %t
; RUN: firtool %t/Harness.fir %t/DUT.fir %t/Queue.fir | FileCheck %s
; RUN: firtool %t/Harness.fir %t/DUT.fir %t/Queue.fir -o /dev/null --output-final-mlir=- | FileCheck %s --check-prefix=OM

; Each input is compiled to low FIRRTL on its own, then linked into the circuit
; of the first input.
; Extmodules link to the public modules and extclasses link to the classes they
; declare.
; Probes, layers, and properties cross the inputs.

; CHECK-LABEL: module Harness_Verification();
; CHECK:         Harness.dut.verification.big_probe
; CHECK:         Harness.dut.q.r
; CHECK-LABEL: module Harness(
; CHECK:         DUT dut (
; CHECK:         assign count = Harness.dut.q.r;

; Private modules whose names collide across inputs are renamed.
; CHECK-LABEL: module DUT_Helper(
; CHECK:         assign out = in + 8'h1;
; CHECK-LABEL: module DUT_Verification();
; CHECK-LABEL: module DUT(
; CHECK:         Queue q (
; CHECK:         DUT_Helper h (
; CHECK-LABEL: module Queue_Helper(
; CHECK:         assign out = ~in;
; CHECK-LABEL: module Queue(
; CHECK:         Queue_Helper h (

; Paths that target the extmodule from the first input target the definition.
; OM-LABEL: om.class @Harness_Class
; OM-NEXT:    om.constant #om.integer<2 : si32>
; OM-NEXT:    %[[base:.+]] = om.frozenbasepath_create %basepath "Harness/dut"
; OM-NEXT:    om.frozenpath_create reference %[[base]] "DUT>acc"
; OM-NEXT:    om.frozenpath_create instance %basepath "Harness/dut:DUT"
; OM-NEXT:    om.frozenpath_create reference %basepath "Harness/dut:DUT>out"
; OM-LABEL: om.class @DUT_Class
; OM-LABEL: om.class private @DUTInfo

;--- Harness.fir
FIRRTL version 7.0.0
circuit Harness :
  layer Verification, bind :

  extclass DUTInfo :
    input depth : Integer
    output d : Integer
    output p : Path

  extmodule DUT knownlayer Verification :
    input clock : Clock
    input reset : UInt<1>
    input in : UInt<8>
    output out : UInt<8>
    output count : Probe<UInt<8>>
    output verif : Probe<UInt<1>, Verification>
    output info : Inst<DUTInfo>

  public module Harness :
    input clock : Clock
    input reset : UInt<1>
    input in : UInt<8>
    output out : UInt<8>
    output count : UInt<8>
    output depth : Integer
    output accPath : Path
    output dutPath : Path
    output outPath : Path

    inst dut of DUT
    connect dut.clock, clock
    connect dut.reset, reset
    connect dut.in, in
    connect out, dut.out
    connect count, read(dut.count)
    layerblock Verification :
      printf(clock, read(dut.verif), "big: %d\n", read(dut.count))
    propassign depth, dut.info.d
    propassign accPath, dut.info.p
    propassign dutPath, path("OMInstanceTarget:~Harness|Harness/dut:DUT")
    propassign outPath, path("OMReferenceTarget:~Harness|Harness/dut:DUT>out")

;--- DUT.fir
FIRRTL version 7.0.0
circuit DUT :
  layer Verification, bind :

  extmodule Queue knownlayer Verification :
    input clock : Clock
    input reset : UInt<1>
    input enq : { valid : UInt<1>, bits : UInt<8> }
    output deq : { valid : UInt<1>, bits : UInt<8> }
    output count : Probe<UInt<8>>
    output depth : Integer

  module Helper :
    input in : UInt<8>
    output out : UInt<8>
    connect out, add(in, UInt<8>(1))

  class DUTInfo :
    input depth : Integer
    output d : Integer
    output p : Path
    propassign d, depth
    propassign p, path("OMReferenceTarget:~DUT|DUT>acc")

  public module DUT :
    input clock : Clock
    input reset : UInt<1>
    input in : UInt<8>
    output out : UInt<8>
    output count : Probe<UInt<8>>
    output verif : Probe<UInt<1>, Verification>
    output info : Inst<DUTInfo>

    inst q of Queue
    inst h of Helper
    connect q.clock, clock
    connect q.reset, reset
    connect h.in, in
    connect q.enq.valid, UInt<1>(1)
    connect q.enq.bits, h.out
    regreset acc : UInt<8>, clock, reset, UInt<8>(0)
    connect acc, q.deq.bits
    connect out, acc
    define count = q.count
    layerblock Verification :
      node big = gt(acc, UInt<8>(100))
      define verif = probe(big)
    object o of DUTInfo
    propassign o.depth, q.depth
    propassign info, o

;--- Queue.fir
FIRRTL version 7.0.0
circuit Queue :
  layer Verification, bind :

  module Helper :
    input in : UInt<8>
    output out : UInt<8>
    connect out, not(in)

  public module Queue :
    input clock : Clock
    input reset : UInt<1>
    input enq : { valid : UInt<1>, bits : UInt<8> }
    output deq : { valid : UInt<1>, bits : UInt<8> }
    output count : Probe<UInt<8>>
    output depth : Integer

    inst h of Helper
    regreset r : UInt<8>, clock, reset, UInt<8>(0)
    regreset v : UInt<1>, clock, reset, UInt<1>(0)
    connect h.in, enq.bits
    when enq.valid :
      connect r, h.out
    connect v, enq.valid
    connect deq.valid, v
    connect deq.bits, r
    define count = probe(r)
    propassign depth, Integer(2)

