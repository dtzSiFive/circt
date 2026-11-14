; RUN: firtool %s -verilog | FileCheck %s --check-prefix=BIND
; RUN: firtool %s -verilog --disable-layers=Debug | FileCheck %s --check-prefix=DISABLED --implicit-check-not=ids

FIRRTL version 7.0.0
circuit Top :
  layer Debug, bind :

  ; A memory whose data is all of one color is hardware of that color: it is
  ; packed into one word as any memory is, and it lives in the layer, reading
  ; its address, enable and clock out of the design.
  ; BIND-LABEL: module ids_16x36(
  ; BIND-LABEL: module Top_Debug();
  ; BIND:         ids_16x36 ids_ext (
  ; BIND-NEXT:      .R0_addr (Top.addr),
  ; BIND-LABEL: module Top(
  ; BIND-NOT:     ids
  ; BIND:       endmodule

  ; DISABLED-LABEL: module Top(
  public module Top :
    input clock : Clock
    input addr : UInt<4>
    input we : UInt<1>
    input id : UInt<32>

    mem ids :
      data-type => { id : UInt<32>, tag : UInt<4> } color Debug
      depth => 16
      read-latency => 1
      write-latency => 1
      reader => r
      writer => w
      read-under-write => undefined
    connect ids.r.addr, addr
    connect ids.r.en, UInt<1>(1)
    connect ids.r.clk, clock
    connect ids.w.addr, addr
    connect ids.w.en, we
    connect ids.w.clk, clock
    connect ids.w.data.id, id
    connect ids.w.data.tag, bits(id, 3, 0)
    connect ids.w.mask.id, UInt<1>(1)
    connect ids.w.mask.tag, UInt<1>(1)
    layerblock Debug :
      printf(clock, UInt<1>(1), "id=%x tag=%x\n", ids.r.data.id, ids.r.data.tag)
