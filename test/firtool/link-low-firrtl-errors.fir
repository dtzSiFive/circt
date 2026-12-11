; RUN: rm -rf %t && split-file %s %t
; RUN: firtool %t/Loop.fir %t/Wire.fir --verify-diagnostics
; RUN: firtool %t/Rec.fir %t/RecBack.fir --verify-diagnostics
; RUN: firtool %t/Mismatch.fir %t/WireNote.fir --verify-diagnostics
; RUN: firtool %t/UnderLayer.fir %t/HasLayer.fir --verify-diagnostics
; RUN: firtool %t/FullReset.fir %t/WireNote.fir --verify-diagnostics
; RUN: firtool %t/FullResetElsewhere.fir %t/Wire.fir -o /dev/null
; RUN: not firtool %t/Mismatch.fir %t/Mismatch.fir 2>&1 | FileCheck %s --check-prefix=DUP

; Each input passes the checks alone; linking reveals the errors.

; DUP: error: circuit 'Mismatch' is defined by more than one input

;--- Loop.fir
FIRRTL version 7.0.0
circuit Loop :
  extmodule Wire :
    input i : UInt<1>
    output o : UInt<1>
  ; expected-error @below {{detected combinational cycle in a FIRRTL module, sample path: Loop.{w.i <- w.o <- w.i}}}
  public module Loop :
    output o : UInt<1>
    inst w of Wire
    connect w.i, w.o
    connect o, w.o

;--- Wire.fir
FIRRTL version 7.0.0
circuit Wire :
  public module Wire :
    input i : UInt<1>
    output o : UInt<1>
    connect o, i

;--- Rec.fir
FIRRTL version 7.0.0
circuit Rec :
  extmodule RecBack :
    input i : UInt<1>
  public module Rec :
    input i : UInt<1>
    ; expected-note @below {{Rec instantiates RecBack here}}
    inst b of RecBack
    connect b.i, i

;--- RecBack.fir
FIRRTL version 7.0.0
circuit RecBack :
  extmodule Rec :
    input i : UInt<1>
  ; expected-error @below {{recursive instantiation}}
  public module RecBack :
    input i : UInt<1>
    ; expected-note @below {{RecBack instantiates Rec here}}
    inst a of Rec
    connect a.i, i

;--- Mismatch.fir
FIRRTL version 7.0.0
circuit Mismatch :
  ; expected-error @below {{cannot link firrtl.extmodule "Wire" to its definition: port "o" has type '!firrtl.uint<2>' in the declaration and '!firrtl.uint<1>' in the definition}}
  extmodule Wire :
    input i : UInt<1>
    output o : UInt<2>
  public module Mismatch :
    output o : UInt<2>
    inst w of Wire
    connect w.i, UInt<1>(0)
    connect o, w.o

;--- WireNote.fir
FIRRTL version 7.0.0
circuit Wire :
  ; expected-note @below {{definition here}}
  public module Wire :
    input i : UInt<1>
    output o : UInt<1>
    connect o, i

;--- UnderLayer.fir
FIRRTL version 7.0.0
circuit UnderLayer :
  layer L, bind :
  extmodule HasLayer :
    input clock : Clock
  public module UnderLayer :
    input clock : Clock
    layerblock L :
      ; expected-note @below {{illegal instantiation under a layerblock here}}
      inst h of HasLayer
      connect h.clock, clock

;--- HasLayer.fir
FIRRTL version 7.0.0
circuit HasLayer :
  layer L, bind :
  ; expected-error @below {{either contains layerblocks or has at least one instance that is or contains a Grand Central companion or layerblocks}}
  public module HasLayer :
    input clock : Clock
    ; expected-note @below {{illegal layerblock here}}
    layerblock L :
      printf(clock, UInt<1>(1), "hi\n")

;--- FullReset.fir
FIRRTL version 7.0.0
circuit FullReset : %[[{"class": "circt.FullResetAnnotation", "target": "~FullReset|FullReset>reset", "resetType": "async"}]]
  extmodule Wire :
    input i : UInt<1>
    output o : UInt<1>
  public module FullReset :
    input reset : AsyncReset
    input i : UInt<1>
    output o : UInt<1>
    ; expected-error @below {{cannot link "Wire" under a full reset: its definition in another input would not be reset}}
    inst w of Wire
    connect w.i, i
    connect o, w.o

;--- FullResetElsewhere.fir
FIRRTL version 7.0.0
circuit FullResetElsewhere : %[[{"class": "circt.FullResetAnnotation", "target": "~FullResetElsewhere|Child>reset", "resetType": "async"}]]
  extmodule Wire :
    input i : UInt<1>
    output o : UInt<1>
  module Child :
    input clock : Clock
    input reset : AsyncReset
    input i : UInt<1>
    output o : UInt<1>
    reg r : UInt<1>, clock
    connect r, i
    connect o, r
  public module FullResetElsewhere :
    input clock : Clock
    input reset : AsyncReset
    input i : UInt<1>
    output o : UInt<1>
    inst c of Child
    connect c.clock, clock
    connect c.reset, reset
    connect c.i, i
    inst w of Wire
    connect w.i, c.o
    connect o, w.o
