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
    ; expected-note @below {{source "src.inst.pc" is declared here}}
    input src : { inst : { op : UInt<5>, pc : UInt<7> color DV }, gid : UInt<32> color DV }
    ; expected-note @below {{destination "dst.inst.pc" is declared here}}
    output dst : { inst : { op : UInt<5>, pc : UInt<7> }, gid : UInt<32> color DV }
    ; expected-error @below {{connection loses layer color: source "src.inst.pc" is colored @DV but destination "dst.inst.pc" is uncolored}}
    connect dst, src

; // -----

; A colored index reaches every leaf of what it selects.
FIRRTL version 7.0.0
circuit Top:
  layer DV, bind:
  public module Top:
    ; expected-note @below {{source "v[cj].inst.pc" is declared here}}
    input v : { inst : { op : UInt<5>, pc : UInt<7> }, gid : UInt<32> color DV }[2]
    input cj : UInt<1> color DV
    ; expected-note @below {{destination "o" is declared here}}
    output o : UInt<7>
    ; expected-error @below {{connection loses layer color: source "v[cj].inst.pc" is colored @DV but destination "o" is uncolored}}
    connect o, v[cj].inst.pc

; // -----

; A connect that loses a color names the hardware on both sides as written.
FIRRTL version 7.0.0
circuit Top:
  layer D, bind:
  public module Top:
    ; expected-note @below {{source "enq.debug_inst" is declared here}}
    input enq : { inst : UInt<32>, debug_inst : UInt<32> color D }
    ; expected-note @below {{destination "wdata" is declared here}}
    wire wdata : UInt<32>
    ; expected-error @below {{connection loses layer color: source "enq.debug_inst" is colored @D but destination "wdata" is uncolored}}
    connect wdata, enq.debug_inst

; // -----

; A source computed by an expression has no name of its own, so a note names
; the colored hardware it reads.
FIRRTL version 7.0.0
circuit Top:
  layer D, bind:
  public module Top:
    ; expected-note @below {{the source reads "debug_inst", which is colored @D}}
    input debug_inst : UInt<32> color D
    input is_rvc : UInt<1>
    ; expected-note @below {{destination "insn" is declared here}}
    output insn : UInt<32>
    ; expected-error @below {{connection loses layer color: the source is colored @D but destination "insn" is uncolored}}
    connect insn, mux(is_rvc, cat(UInt<16>(0), bits(debug_inst, 15, 0)), debug_inst)

; // -----

; A temporary that a front end names is looked through to what it reads.
FIRRTL version 7.0.0
circuit Top:
  layer D, bind:
  public module Top:
    input clock : Clock
    ; expected-note @below {{destination "tag" is declared here}}
    output tag : UInt<6>
    ; expected-note @below {{the source reads "r.debug_inst", which is colored @D}}
    reg r : { inst : UInt<32>, debug_inst : UInt<32> color D }, clock
    invalidate r
    ; expected-note @below {{source "_tag_T" is declared here}}
    node _tag_T = bits(r.debug_inst, 5, 0)
    ; expected-error @below {{connection loses layer color: source "_tag_T" is colored @D but destination "tag" is uncolored}}
    connect tag, _tag_T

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
