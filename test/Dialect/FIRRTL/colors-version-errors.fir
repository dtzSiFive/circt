; RUN: circt-translate -import-firrtl -verify-diagnostics -split-input-file %s

FIRRTL version 6.0.0
circuit Test:
  layer Debug, bind:
  public module Test:
    ; expected-error @below {{colored types are a FIRRTL 7.0.0+ feature, but the specified FIRRTL version was 6.0.0}}
    wire w : { v : UInt<8> color Debug }
    invalidate w

; // -----

; `color` is a contextual keyword, so it stays usable as an identifier.
FIRRTL version 6.0.0
circuit Test:
  public module Test:
    wire color : UInt<8>
    wire w : { color : UInt<8> }
    invalidate color
    invalidate w

; // -----

; A port named `color` still parses: the postfix is only recognized on the
; same line as the type it follows.
FIRRTL version 6.0.0
circuit Test:
  public module Test:
    output color : UInt<8>
    wire w : UInt<8>
    connect color, w
    invalidate w
