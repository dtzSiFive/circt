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

; // -----

; A statement in a layerblock may not read hardware colored with a layer that
; is not on the layerblock's path.
FIRRTL version 7.0.0
circuit Top:
  layer D, bind:
  layer Verification, bind:
  public module Top:
    input clock : Clock
    input commit : UInt<1>
    ; expected-note @below {{"wb_data" is declared here}}
    input wb_data : UInt<64> color D
    ; expected-note @below {{the layerblock of @Verification is here}}
    layerblock Verification :
      ; expected-error @below {{cannot combine "wb_data" colored @D with the enclosing layerblock of @Verification: the layer hierarchy is a tree, so these colors have no join}}
      printf(clock, commit, "MT %x\n", wb_data)

; // -----

; An instance whose ports are colored with a sibling of the layerblock it is in.
FIRRTL version 7.0.0
circuit Top:
  layer L, bind:
  layer M, bind:
  module Child:
    input i : UInt<8> color M
  public module Top:
    input d : UInt<8>
    ; expected-error @below {{cannot combine "c.i" colored @M with the enclosing layerblock of @L: the layer hierarchy is a tree, so these colors have no join}}
    layerblock L :
      ; expected-note @below {{"c.i" is declared here}}
      inst c of Child
      connect c.i, d
