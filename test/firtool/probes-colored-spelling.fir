; RUN: firtool %s -verilog --lowering-options=locationInfoStyle=none > %t.bind.sv
; RUN: sed 's/Probe<UInt<8> color DV>/Probe<UInt<8>, DV>/g' %s | firtool --format=fir -verilog --lowering-options=locationInfoStyle=none | diff %t.bind.sv -
; RUN: firtool %s -verilog --lowering-options=locationInfoStyle=none --enable-layers=DV > %t.en.sv
; RUN: sed 's/Probe<UInt<8> color DV>/Probe<UInt<8>, DV>/g' %s | firtool --format=fir -verilog --lowering-options=locationInfoStyle=none --enable-layers=DV | diff %t.en.sv -
; RUN: firtool %s -verilog --lowering-options=locationInfoStyle=none --disable-layers=DV > %t.dis.sv
; RUN: sed 's/Probe<UInt<8> color DV>/Probe<UInt<8>, DV>/g' %s | firtool --format=fir -verilog --lowering-options=locationInfoStyle=none --disable-layers=DV | diff %t.dis.sv -
; RUN: FileCheck %s --input-file=%t.bind.sv

; `Probe<T color C>` and the spec's `Probe<T, C>` are one type, so they
; compile to the same Verilog in every build, on a private module and on a
; public one.

; CHECK-LABEL: module Top_DV();
; CHECK:         $fwrite(32'h80000002, "seen = %d", Top.c.dV.r);
; CHECK-LABEL: FILE "ref_Top.sv"
; CHECK:         `define ref_Top_p c.dV.r

FIRRTL version 7.0.0
circuit Top :
  layer DV, bind:
  module Child :
    input clock : Clock
    input x : UInt<8>
    output o : Probe<UInt<8> color DV>
    layerblock DV :
      reg r : UInt<8>, clock
      connect r, x
      define o = probe(r)

  public module Top :
    input clock : Clock
    input v : UInt<8>
    output p : Probe<UInt<8> color DV>
    inst c of Child
    connect c.clock, clock
    connect c.x, v
    define p = c.o
    layerblock DV :
      printf(clock, UInt<1>(1), "seen = %d", read(c.o))
