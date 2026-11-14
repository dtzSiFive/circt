; RUN: firtool %s -verilog | FileCheck %s --check-prefix=BIND
; RUN: firtool %s -verilog --disable-layers=Debug | FileCheck %s --check-prefix=DISABLED --implicit-check-not=ids --implicit-check-not=Debug
; RUN: rm -rf %t
; RUN: firtool %s -split-verilog -o %t --repl-seq-mem --repl-seq-mem-file=mems.conf
; RUN: FileCheck %s --check-prefix=CONF --input-file=%t/mems.conf

FIRRTL version 7.0.0
circuit Top :
  layer Debug, bind :

  ; A memory whose data is all of one color is hardware of that color: it is
  ; packed into one word as any memory is, and it lives in the layer, reading
  ; its address, enable and clock out of the design.
  ;
  ; A memory of a bundle with a colored field is two memories.  The uncolored
  ; fields are the memory the design has without the colored field, packed
  ; into one word; the colored field is a memory of its own in the layer.  A
  ; CHIRRTL memory, which is what Chisel writes, is split the same way.
  ; BIND-LABEL: module insts_Debug_16x32(
  ; BIND-LABEL: module log_Debug_16x16(
  ; BIND-LABEL: module Top_Debug();
  ; BIND:         ids_16x36 ids_ext (
  ; BIND-NEXT:      .R0_addr (Top.addr),
  ; BIND:         insts_Debug_16x32 insts_Debug_ext (
  ; BIND-NEXT:      .R0_addr (Top.addr),
  ; BIND:         log_Debug_16x16 log_Debug_ext (
  ; BIND-LABEL: module insts_16x12(
  ; BIND-LABEL: module log_16x7(
  ; BIND-LABEL: module Top(
  ; BIND-NOT:     ids
  ; BIND:         insts_16x12 insts_ext (
  ; BIND:         log_16x7 log_ext (
  ; BIND:       endmodule

  ; DISABLED-LABEL: module insts_16x12(
  ; DISABLED-LABEL: module log_16x7(
  ; DISABLED-LABEL: module Top(
  ; DISABLED:         insts_16x12 insts_ext (
  ; DISABLED:         log_16x7 log_ext (

  ; Each part of a memory is replaced by a macro of its own.
  ; CONF-DAG: name insts_ext depth 16 width 12 ports write,read
  ; CONF-DAG: name log_ext depth 16 width 7 ports write,read
  ; CONF-DAG: name ids_ext depth 16 width 36
  ; CONF-DAG: name insts_Debug_ext depth 16 width 32 ports write,read
  ; CONF-DAG: name log_Debug_ext depth 16 width 16 ports write,read
  public module Top :
    input clock : Clock
    input addr : UInt<4>
    input we : UInt<1>
    input id : UInt<32>
    output op : UInt<5>
    output pc : UInt<7>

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

    mem insts :
      data-type => { op : UInt<5>, pc : UInt<7>, id : UInt<32> color Debug }
      depth => 16
      read-latency => 1
      write-latency => 1
      reader => r
      writer => w
      read-under-write => undefined
    connect insts.r.addr, addr
    connect insts.r.en, UInt<1>(1)
    connect insts.r.clk, clock
    connect op, insts.r.data.op
    connect insts.w.addr, addr
    connect insts.w.en, we
    connect insts.w.clk, clock
    connect insts.w.data.op, bits(id, 4, 0)
    connect insts.w.data.pc, bits(id, 11, 5)
    connect insts.w.data.id, id
    connect insts.w.mask.op, UInt<1>(1)
    connect insts.w.mask.pc, UInt<1>(1)
    connect insts.w.mask.id, UInt<1>(1)
    layerblock Debug :
      printf(clock, UInt<1>(1), "pc=%x id=%x\n", insts.r.data.pc, insts.r.data.id)

    smem log : { pc : UInt<7>, id : UInt<16> color Debug }[16], undefined
    node la = addr
    infer mport lr = log[la], clock
    connect pc, lr.pc
    when we :
      infer mport lw = log[addr], clock
      connect lw.pc, bits(id, 6, 0)
      connect lw.id, bits(id, 15, 0)
    layerblock Debug :
      printf(clock, UInt<1>(1), "log id=%x\n", lr.id)
