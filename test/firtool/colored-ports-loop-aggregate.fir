; RUN: firtool %s -verilog --preserve-aggregate=1d-vec --verify-diagnostics
; RUN: firtool %s -verilog --preserve-aggregate=1d-vec --verify-diagnostics --enable-layers=A
; RUN: firtool %s -verilog --preserve-aggregate=1d-vec --verify-diagnostics --disable-layers=A

; EXPERIMENTAL.  A combinational loop through colored vector ports that are
; kept whole is a loop in every build, and is reported in the names the
; program uses.
FIRRTL version 7.0.0
circuit Top:
  layer A, bind:
  module Child:
    input x : UInt<8>
    input i : UInt<8>[2] color A
    output o : UInt<8>[2] color A
    connect o[0], i[0]
    connect o[1], x
  ; expected-error @below {{detected combinational cycle in a FIRRTL module, sample path: Top.{c.i[0] <- c.o[0] <- c.i[0]}}}
  public module Top:
    input x : UInt<8>
    inst c of Child
    connect c.x, x
    connect c.i[0], c.o[0]
    connect c.i[1], x
