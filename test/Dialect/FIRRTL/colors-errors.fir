; RUN: circt-translate -import-firrtl -verify-diagnostics -split-input-file %s

; An intrinsic spells its result type in FIR, and the parser keeps what is
; written, so a color-dropping spelling is caught where it is written.
FIRRTL version 7.0.0
circuit Top:
  layer DV, bind:
  public module Top:
    input clk : Clock
    input en : UInt<1>
    output o : Clock
    wire c : Clock color DV
    connect c, clk
    ; expected-error @below {{result loses layer color: an operand is colored @DV but the result is uncolored}}
    node g = intrinsic(circt_clock_gate : Clock, c, en)
    connect o, g

; // -----

; A color names when hardware exists, and a probe is not hardware: the color
; goes on the probed type, as in Probe<UInt<8> color DV>.
FIRRTL version 7.0.0
circuit Top:
  layer DV, bind:
  public module Top:
    ; expected-error @below {{only hardware types can be colored}}
    output p : Probe<UInt<8>> color DV

; // -----

; A connect of a whole bundle is checked field by field, against the colors of
; the destination's own fields.
FIRRTL version 7.0.0
circuit Top:
  layer DV, bind:
  public module Top:
    input src : { inst : { op : UInt<5>, pc : UInt<7> color DV }, gid : UInt<32> color DV }
    output dst : { inst : { op : UInt<5>, pc : UInt<7> }, gid : UInt<32> color DV }
    ; expected-error @below {{connection loses layer color: source is colored @DV but the destination is uncolored}}
    connect dst, src

; // -----

; A colored index reaches every leaf of what it selects.
FIRRTL version 7.0.0
circuit Top:
  layer DV, bind:
  public module Top:
    input v : { inst : { op : UInt<5>, pc : UInt<7> }, gid : UInt<32> color DV }[2]
    input cj : UInt<1> color DV
    output o : UInt<7>
    ; expected-error @below {{connection loses layer color: source is colored @DV but the destination is uncolored}}
    connect o, v[cj].inst.pc
