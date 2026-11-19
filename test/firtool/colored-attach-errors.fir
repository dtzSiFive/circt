; RUN: firtool %s -verilog --split-input-file --verify-diagnostics

; An attach joins its operands into one net, which carries data both ways, so
; colored analog hardware may only be attached to hardware that exists in the
; same builds.

; A colored analog attached to a base one would put the layer's net into the
; base design.
FIRRTL version 7.0.0
circuit Top:
  layer A, bind:
  extmodule Drv:
    output p : Analog<1>
  public module Top:
    inst drv of Drv
    wire ca : Analog<1> color A
    ; expected-error @below {{'firrtl.attach' op attaches operands that do not exist in the same builds: operand 0 exists only when layer @A is enabled, but operand 1 exists in every build}}
    attach(ca, drv.p)

; // -----

; A connect of analog values is an attach.
FIRRTL version 7.0.0
circuit Top:
  layer A, inline:
  public module Top:
    output base : Analog<1>
    wire x : Analog<1> color A
    ; expected-error @below {{'firrtl.attach' op attaches operands that do not exist in the same builds: operand 0 exists in every build, but operand 1 exists only when layer @A is enabled}}
    connect base, x

; // -----

; An attach in the colored operand's layer still reaches the base design.
FIRRTL version 7.0.0
circuit Top:
  layer A, inline:
  extmodule Drv:
    output p : Analog<1>
  public module Top:
    ; expected-note @below {{operand is defined here}}
    output base : Analog<1>
    wire x : Analog<1> color A
    ; expected-note @below {{enclosing layer block is defined here}}
    layerblock A:
      inst d1 of Drv
      attach(x, d1.p)
      ; expected-error @below {{'firrtl.attach' op attaches to "base" which is defined outside its enclosing layer block for layer @A}}
      attach(x, base)

; // -----

; A nested layer's attach would join the net only in some of the builds where
; it exists.
FIRRTL version 7.0.0
circuit Top:
  layer A, inline:
    layer B, inline:
  public module Top:
    ; expected-note @below {{operand is defined here}}
    wire x : Analog<1> color A
    wire y : Analog<1> color A
    layerblock A:
      ; expected-note @below {{enclosing layer block is defined here}}
      layerblock B:
        ; expected-error @below {{'firrtl.attach' op attaches to "x" which is defined outside its enclosing layer block for layer @A::@B}}
        attach(x, y)

; // -----

; An attach under a colored condition is placed unconditionally, which would
; put the layer's net into the base design.
FIRRTL version 7.0.0
circuit Top:
  layer A, inline:
  extmodule Drv:
    output p : Analog<1>
  public module Top:
    input c : UInt<1>
    output base : Analog<1>
    inst d1 of Drv
    wire k : UInt<1> color A
    connect k, c
    when k:
      ; expected-error @below {{'firrtl.attach' op is deeper than what it attaches: it happens only when layer @A is enabled, but operand 0 exists in every build}}
      attach(base, d1.p)
