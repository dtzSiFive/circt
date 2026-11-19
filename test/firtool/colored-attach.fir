; RUN: firtool %s | FileCheck %s --check-prefix=BIND
; RUN: firtool %s -disable-layers=A | FileCheck %s --check-prefix=OFF
; RUN: firtool %s -enable-layers=A | FileCheck %s --check-prefix=ON

; Analog wires of one color attached to each other.  The attach exists where
; its operands do, so it is lowered into their layer with them.

FIRRTL version 7.0.0
circuit Top:
  layer A, bind:
  extmodule Drv:
    output p : Analog<1>

  ; BIND-LABEL: module Top_A();
  ; BIND-NEXT:    wire [[NET:.+]];
  ; BIND-NEXT:    Drv d1 (
  ; BIND-NEXT:      .p ([[NET]])
  ; BIND-NEXT:    );
  ; BIND-NEXT:    Drv d2 (
  ; BIND-NEXT:      .p ([[NET]])
  ; BIND-NEXT:    );
  ; BIND-NEXT:  endmodule
  ; BIND-LABEL: module Top(
  ; BIND-NOT:     Drv
  ; BIND:       endmodule

  ; OFF-NOT: Drv

  ; ON-LABEL: module Top(
  ; ON:         wire [[NET:.+]];
  ; ON-NEXT:    Drv d1 (
  ; ON-NEXT:      .p ([[NET]])
  ; ON-NEXT:    );
  ; ON-NEXT:    Drv d2 (
  ; ON-NEXT:      .p ([[NET]])
  ; ON-NEXT:    );
  ; ON-NEXT:  endmodule
  public module Top:
    output base : Analog<1>
    wire x : Analog<1> color A
    wire y : Analog<1> color A
    layerblock A:
      inst d1 of Drv
      inst d2 of Drv
      attach(x, d1.p)
      attach(y, d2.p)
    attach(x, y)
