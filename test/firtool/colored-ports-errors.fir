; RUN: firtool %s -verilog --split-input-file --verify-diagnostics

; EXPERIMENTAL.  Colored ports a program may not write, diagnosed in the
; terms the program uses.

; A combinational loop through a colored input and a colored output is a loop
; in every build where the color exists, the bound one included.
FIRRTL version 7.0.0
circuit Top:
  layer A, bind:
  module Child:
    input i : UInt<8> color A
    output o : UInt<8> color A
    connect o, i
  ; expected-error @below {{detected combinational cycle in a FIRRTL module}}
  public module Top:
    inst c of Child
    connect c.i, c.o

; // -----

; A colored input left unconnected is an uninitialized sink, diagnosed before
; the input is lowered.
FIRRTL version 7.0.0
circuit Top:
  layer A, bind:
  module Child:
    input i : UInt<8> color A
  public module Top:
    ; expected-error @below {{sink "c.i" not fully initialized in "Top"}}
    inst c of Child

; // -----

; A colored input may not be connected from deeper than its color: the
; connection would not exist in every build where the input does.
FIRRTL version 7.0.0
circuit Top:
  layer A, bind:
    layer B, bind:
  module Child:
    input i : UInt<8> color A
  public module Top:
    input a : UInt<8>
    ; expected-note @below {{destination is defined here}}
    inst c of Child
    layerblock A:
      ; expected-note @below {{enclosing layer block is defined here}}
      layerblock B:
        ; expected-error @below {{connects to a destination which is defined outside its enclosing layer block}}
        connect c.i, a

; // -----

; Extracting an instance flips its ports, and a colored input has no flipped
; form.
FIRRTL version 7.0.0
circuit Top: %[[{"class":"sifive.enterprise.firrtl.MarkDUTAnnotation","target":"~|Dut"},{"class":"sifive.enterprise.firrtl.ExtractBlackBoxAnnotation","target":"~|Leaf","filename":"BlackBoxes.txt","prefix":"bb"}]]
  layer A, bind:
  module Leaf:
    input i : UInt<8> color A
  module Dut:
    input v : UInt<8>
    ; expected-error @below {{cannot extract an instance whose module has a colored input}}
    inst l of Leaf
    connect l.i, v
  public module Top:
    input v : UInt<8>
    inst dut of Dut
    connect dut.v, v
