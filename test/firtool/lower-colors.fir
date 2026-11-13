; RUN: firtool %s | FileCheck %s --check-prefix=BIND
; RUN: firtool -disable-layers=Debug %s | FileCheck %s --check-prefix=OFF --implicit-check-not=Debug

; Adam's Instruction example: one bundle, declared once, with an uncolored
; opcode and a Debug-colored globalId, flowing through a pipeline of registers.
; The user writes one connect per stage; LowerColors splits each of them and
; puts the Debug half in a layerblock, which LowerLayers then extracts into the
; bind module.

FIRRTL version 7.0.0
circuit Instruction:
  layer Debug, bind:

  public module Instruction:
    input clock : Clock
    input opcode : UInt<7>
    input globalId : UInt<128>
    input valid : UInt<1>
    output out : UInt<7>

    wire inst : { opcode : UInt<7>, globalId : UInt<128> color Debug }
    connect inst.opcode, opcode
    ; An uncolored source driving a colored sink is a gain, which is legal.
    connect inst.globalId, globalId

    reg s1 : { opcode : UInt<7>, globalId : UInt<128> color Debug }, clock
    reg s2 : { opcode : UInt<7>, globalId : UInt<128> color Debug }, clock
    reg s3 : { opcode : UInt<7>, globalId : UInt<128> color Debug }, clock

    ; One connect per stage, carrying both halves of the bundle.
    connect s1, inst
    connect s2, s1
    connect s3, s2

    connect out, s3.opcode

    ; Something in the Debug build observes the id that came out of the pipe.
    printf(clock, valid, "retire id=%x opcode=%x\n", s3.globalId, s3.opcode)

; With the layer enabled, the design keeps only the uncolored pipeline and the
; Debug half of every declaration is extracted into the bind collateral, which
; reads what it needs out of the design through hierarchical references.
; BIND:       module Instruction_Debug();
; BIND:         var logic [127:0] s1_globalId_Debug;
; BIND:         var logic [127:0] s2_globalId_Debug;
; BIND:         var logic [127:0] s3_globalId_Debug;
; BIND:         $fwrite({{.*}}, "retire id=%x opcode=%x\n", s3_globalId_Debug,
; BIND-NEXT:            Instruction.s3_opcode);
; BIND:         s1_globalId_Debug <= Instruction.globalId;
; BIND:         s2_globalId_Debug <= s1_globalId_Debug;
; BIND:         s3_globalId_Debug <= s2_globalId_Debug;
; BIND:       endmodule

; BIND:       module Instruction(
; BIND:         var logic [6:0] s1_opcode;
; BIND-NEXT:    var logic [6:0] s2_opcode;
; BIND-NEXT:    var logic [6:0] s3_opcode;
; BIND:         assign out = s3_opcode;
; BIND:       endmodule

; The bind file is the emitted collateral for the layer.
; BIND:       FILE "layers-Instruction-Debug.sv"
; BIND:       bind Instruction Instruction_Debug debug ();

; With the layer disabled, the Debug half of every declaration is gone, and so
; is the bind file: nothing is left that names the layer.
; OFF:        module Instruction(
; OFF:          var logic [6:0] s1_opcode;
; OFF:          assign out = s3_opcode;
; OFF:        endmodule
