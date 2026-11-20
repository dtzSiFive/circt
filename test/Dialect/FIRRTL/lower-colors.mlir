// RUN: circt-opt --pass-pipeline='builtin.module(firrtl.circuit(firrtl.module(firrtl-lower-colors)))' %s | FileCheck %s

firrtl.circuit "Top" {
  firrtl.layer @Debug bind {}
  firrtl.layer @DV bind {
    firrtl.layer @Trace bind {}
  }

  firrtl.module @Top() {}

  // A wholly colored ground wire has an empty uncolored residue, so nothing is
  // left behind: the declaration moves into the layerblock and drops its color.
  // CHECK-LABEL: firrtl.module @GroundWire
  // CHECK-NEXT:    firrtl.layerblock @DV {
  // CHECK-NEXT:      %w_DV = firrtl.wire : !firrtl.uint<8>
  // CHECK-NEXT:      firrtl.connect %w_DV, %in : !firrtl.uint<8>
  // CHECK-NEXT:    }
  firrtl.module @GroundWire(in %in: !firrtl.uint<8>) {
    %w = firrtl.wire : !firrtl.colored<uint<8>, @DV>
    firrtl.connect %w, %in : !firrtl.colored<uint<8>, @DV>, !firrtl.uint<8>
  }

  // A mixed bundle splits: the uncolored residue keeps the name and the
  // position, the colored part becomes a sibling declaration in the layerblock.
  // CHECK-LABEL: firrtl.module @MixedWire
  // CHECK-NEXT:    %w = firrtl.wire : !firrtl.bundle<opcode: uint<7>>
  // CHECK-NEXT:    %[[O:.+]] = firrtl.subfield %w[opcode]
  // CHECK-NEXT:    firrtl.connect %[[O]], %opcode
  // CHECK-NEXT:    firrtl.layerblock @Debug {
  // CHECK-NEXT:      %w_Debug = firrtl.wire : !firrtl.bundle<globalId: uint<128>>
  // CHECK-NEXT:      %[[G:.+]] = firrtl.subfield %w_Debug[globalId]
  // CHECK-NEXT:      firrtl.connect %[[G]], %id
  firrtl.module @MixedWire(in %opcode: !firrtl.uint<7>, in %id: !firrtl.uint<128>) {
    %w = firrtl.wire : !firrtl.bundle<opcode: uint<7>, globalId: colored<uint<128>, @Debug>>
    %0 = firrtl.subfield %w[opcode] : !firrtl.bundle<opcode: uint<7>, globalId: colored<uint<128>, @Debug>>
    %1 = firrtl.subfield %w[globalId] : !firrtl.bundle<opcode: uint<7>, globalId: colored<uint<128>, @Debug>>
    firrtl.connect %0, %opcode : !firrtl.uint<7>, !firrtl.uint<7>
    firrtl.connect %1, %id : !firrtl.colored<uint<128>, @Debug>, !firrtl.uint<128>
  }

  // One whole-bundle connect between two mixed values decomposes into one
  // connect per partition, and each lands in the block that owns its sink.
  // CHECK-LABEL: firrtl.module @WholeConnect
  // CHECK:         %a = firrtl.wire : !firrtl.bundle<opcode: uint<7>>
  // CHECK-NEXT:    %b = firrtl.wire : !firrtl.bundle<opcode: uint<7>>
  // CHECK-NEXT:    %[[BO:.+]] = firrtl.subfield %b[opcode]
  // CHECK-NEXT:    %[[AO:.+]] = firrtl.subfield %a[opcode]
  // CHECK-NEXT:    firrtl.connect %[[BO]], %[[AO]]
  // CHECK-NEXT:    firrtl.layerblock @Debug {
  // CHECK:           firrtl.connect %{{.+}}, %{{.+}} : !firrtl.uint<128>
  firrtl.module @WholeConnect() {
    %a = firrtl.wire : !firrtl.bundle<opcode: uint<7>, globalId: colored<uint<128>, @Debug>>
    %b = firrtl.wire : !firrtl.bundle<opcode: uint<7>, globalId: colored<uint<128>, @Debug>>
    firrtl.connect %b, %a : !firrtl.bundle<opcode: uint<7>, globalId: colored<uint<128>, @Debug>>, !firrtl.bundle<opcode: uint<7>, globalId: colored<uint<128>, @Debug>>
  }

  // The connect descends only to where the two sides agree on a partition, so
  // an uncolored aggregate under a mixed one is connected whole rather than
  // exploded to leaves.
  // CHECK-LABEL: firrtl.module @KeepAggregateWhole
  // CHECK:         firrtl.connect %{{.+}}, %{{.+}} : !firrtl.bundle<x: uint<4>, y: uint<4>>
  firrtl.module @KeepAggregateWhole() {
    %a = firrtl.wire : !firrtl.bundle<meta: bundle<x: uint<4>, y: uint<4>>, id: colored<uint<128>, @Debug>>
    %b = firrtl.wire : !firrtl.bundle<meta: bundle<x: uint<4>, y: uint<4>>, id: colored<uint<128>, @Debug>>
    firrtl.connect %b, %a : !firrtl.bundle<meta: bundle<x: uint<4>, y: uint<4>>, id: colored<uint<128>, @Debug>>, !firrtl.bundle<meta: bundle<x: uint<4>, y: uint<4>>, id: colored<uint<128>, @Debug>>
  }

  // A connect from an uncolored source to a colored sink is legal by the
  // gain-only law, and the source is captured across the membrane rather than
  // duplicated.
  // CHECK-LABEL: firrtl.module @GainAcrossMembrane
  // CHECK-NEXT:    %n = firrtl.node %in
  // CHECK-NEXT:    firrtl.layerblock @DV {
  // CHECK-NEXT:      %w_DV = firrtl.wire : !firrtl.uint<8>
  // CHECK-NEXT:      firrtl.connect %w_DV, %n
  firrtl.module @GainAcrossMembrane(in %in: !firrtl.uint<8>) {
    %n = firrtl.node %in : !firrtl.uint<8>
    %w = firrtl.wire : !firrtl.colored<uint<8>, @DV>
    firrtl.connect %w, %n : !firrtl.colored<uint<8>, @DV>, !firrtl.uint<8>
  }

  // Last-connect survives the split.  A sink has exactly one color, so all of
  // its drives land in the same block, in the order they were written.
  // CHECK-LABEL: firrtl.module @LastConnect
  // CHECK-NEXT:    firrtl.layerblock @DV {
  // CHECK-NEXT:      %w_DV = firrtl.wire : !firrtl.uint<8>
  // CHECK-NEXT:      firrtl.connect %w_DV, %a
  // CHECK-NEXT:      firrtl.connect %w_DV, %b
  firrtl.module @LastConnect(in %a: !firrtl.uint<8>, in %b: !firrtl.uint<8>) {
    %w = firrtl.wire : !firrtl.colored<uint<8>, @DV>
    firrtl.connect %w, %a : !firrtl.colored<uint<8>, @DV>, !firrtl.uint<8>
    firrtl.connect %w, %b : !firrtl.colored<uint<8>, @DV>, !firrtl.uint<8>
  }

  // An expression carries the join of its operands' colors, so it moves into
  // the block of that color and the uncolored operand is captured.
  // CHECK-LABEL: firrtl.module @Join
  // CHECK-NEXT:    firrtl.layerblock @DV {
  // CHECK-NEXT:      %dv_DV = firrtl.wire : !firrtl.uint<8>
  // CHECK-NEXT:      %r_DV = firrtl.wire : !firrtl.uint<9>
  // CHECK-NEXT:      %[[ADD:.+]] = firrtl.add %dv_DV, %a : (!firrtl.uint<8>, !firrtl.uint<8>) -> !firrtl.uint<9>
  // CHECK-NEXT:      firrtl.connect %r_DV, %[[ADD]]
  firrtl.module @Join(in %a: !firrtl.uint<8>) {
    %dv = firrtl.wire : !firrtl.colored<uint<8>, @DV>
    %r = firrtl.wire : !firrtl.colored<uint<9>, @DV>
    %0 = firrtl.add %dv, %a : (!firrtl.colored<uint<8>, @DV>, !firrtl.uint<8>) -> !firrtl.colored<uint<9>, @DV>
    firrtl.connect %r, %0 : !firrtl.colored<uint<9>, @DV>, !firrtl.colored<uint<9>, @DV>
  }

  // A register splits with the clock captured across the membrane.
  // CHECK-LABEL: firrtl.module @Register
  // CHECK-NEXT:    %r = firrtl.reg %clock : !firrtl.clock, !firrtl.bundle<opcode: uint<7>>
  // CHECK-NEXT:    firrtl.layerblock @Debug {
  // CHECK-NEXT:      %r_Debug = firrtl.reg %clock : !firrtl.clock, !firrtl.bundle<globalId: uint<128>>
  firrtl.module @Register(in %clock: !firrtl.clock) {
    %r = firrtl.reg %clock : !firrtl.clock, !firrtl.bundle<opcode: uint<7>, globalId: colored<uint<128>, @Debug>>
  }

  // A regreset whose register is uniform in one color keeps the whole reset
  // value, captured across the membrane.
  // CHECK-LABEL: firrtl.module @RegReset
  // CHECK-NEXT:    %[[C:.+]] = firrtl.constant 0
  // CHECK-NEXT:    firrtl.layerblock @DV {
  // CHECK-NEXT:      %r_DV = firrtl.regreset %clock, %reset, %[[C]] : !firrtl.clock, !firrtl.uint<1>, !firrtl.uint<8>, !firrtl.uint<8>
  firrtl.module @RegReset(in %clock: !firrtl.clock, in %reset: !firrtl.uint<1>) {
    %c0 = firrtl.constant 0 : !firrtl.uint<8>
    %r = firrtl.regreset %clock, %reset, %c0 : !firrtl.clock, !firrtl.uint<1>, !firrtl.uint<8>, !firrtl.colored<uint<8>, @DV>
  }

  // The reset value may be narrower than the register.
  // CHECK-LABEL: firrtl.module @RegResetNarrow
  // CHECK-NEXT:    %[[C:.+]] = firrtl.constant 0
  // CHECK-NEXT:    firrtl.layerblock @DV {
  // CHECK-NEXT:      %r_DV = firrtl.regreset %clock, %reset, %[[C]] : !firrtl.clock, !firrtl.uint<1>, !firrtl.uint<1>, !firrtl.uint<32>
  firrtl.module @RegResetNarrow(in %clock: !firrtl.clock, in %reset: !firrtl.uint<1>) {
    %c0 = firrtl.constant 0 : !firrtl.uint<1>
    %r = firrtl.regreset %clock, %reset, %c0 : !firrtl.clock, !firrtl.uint<1>, !firrtl.uint<1>, !firrtl.colored<uint<32>, @DV>
  }

  // A split reset value may be narrower than the register, part by part.
  // CHECK-LABEL: firrtl.module @RegResetNarrowSplit
  // CHECK-NEXT:    %init = firrtl.wire : !firrtl.bundle<a: uint<4>>
  // CHECK-NEXT:    %r = firrtl.regreset %clock, %reset, %init : !firrtl.clock, !firrtl.uint<1>, !firrtl.bundle<a: uint<4>>, !firrtl.bundle<a: uint<8>>
  // CHECK-NEXT:    firrtl.layerblock @DV {
  // CHECK-NEXT:      %init_DV = firrtl.wire : !firrtl.bundle<b: uint<4>>
  // CHECK-NEXT:      %r_DV = firrtl.regreset %clock, %reset, %init_DV : !firrtl.clock, !firrtl.uint<1>, !firrtl.bundle<b: uint<4>>, !firrtl.bundle<b: uint<8>>
  firrtl.module @RegResetNarrowSplit(in %clock: !firrtl.clock, in %reset: !firrtl.uint<1>) {
    %init = firrtl.wire : !firrtl.bundle<a: uint<4>, b: colored<uint<4>, @DV>>
    %r = firrtl.regreset %clock, %reset, %init : !firrtl.clock, !firrtl.uint<1>, !firrtl.bundle<a: uint<4>, b: colored<uint<4>, @DV>>, !firrtl.bundle<a: uint<8>, b: colored<uint<8>, @DV>>
  }

  // A nested color needs a nested layerblock, and the ancestor's block is
  // created around it.  The ancestor's own operations stay ahead of the nested
  // block, so what the nested block captures is defined before it.
  // CHECK-LABEL: firrtl.module @NestedColor
  // CHECK-NEXT:    firrtl.layerblock @DV {
  // CHECK-NEXT:      %d_DV = firrtl.wire : !firrtl.uint<8>
  // CHECK-NEXT:      firrtl.connect %d_DV, %in
  // CHECK-NEXT:      firrtl.layerblock @DV::@Trace {
  // CHECK-NEXT:        %t_DV_Trace = firrtl.wire : !firrtl.uint<8>
  // CHECK-NEXT:        firrtl.connect %t_DV_Trace, %d_DV
  firrtl.module @NestedColor(in %in: !firrtl.uint<8>) {
    %d = firrtl.wire : !firrtl.colored<uint<8>, @DV>
    %t = firrtl.wire : !firrtl.colored<uint<8>, @DV::@Trace>
    firrtl.connect %d, %in : !firrtl.colored<uint<8>, @DV>, !firrtl.uint<8>
    firrtl.connect %t, %d : !firrtl.colored<uint<8>, @DV::@Trace>, !firrtl.colored<uint<8>, @DV>
  }

  // Two colors in one declaration produce two sibling declarations, one per
  // block, and the uncolored residue stays outside.
  // CHECK-LABEL: firrtl.module @TwoColors
  // CHECK-NEXT:    %w = firrtl.wire : !firrtl.bundle<a: uint<1>>
  // CHECK-NEXT:    firrtl.layerblock @DV {
  // CHECK-NEXT:      %w_DV = firrtl.wire : !firrtl.bundle<c: uint<3>>
  // CHECK-NEXT:    }
  // CHECK-NEXT:    firrtl.layerblock @Debug {
  // CHECK-NEXT:      %w_Debug = firrtl.wire : !firrtl.bundle<b: uint<2>>
  firrtl.module @TwoColors() {
    %w = firrtl.wire : !firrtl.bundle<a: uint<1>, b: colored<uint<2>, @Debug>, c: colored<uint<3>, @DV>>
  }

  // A vector whose element type is uniformly colored is one partition, so it
  // stays a vector and a subindex just re-indexes inside the block.
  // CHECK-LABEL: firrtl.module @Vector
  // CHECK-NEXT:    firrtl.layerblock @DV {
  // CHECK-NEXT:      %v_DV = firrtl.wire : !firrtl.vector<uint<8>, 4>
  // CHECK-NEXT:      %[[E:.+]] = firrtl.subindex %v_DV[2]
  // CHECK-NEXT:      firrtl.connect %[[E]], %in
  firrtl.module @Vector(in %in: !firrtl.uint<8>) {
    %v = firrtl.wire : !firrtl.vector<colored<uint<8>, @DV>, 4>
    %0 = firrtl.subindex %v[2] : !firrtl.vector<colored<uint<8>, @DV>, 4>
    firrtl.connect %0, %in : !firrtl.colored<uint<8>, @DV>, !firrtl.uint<8>
  }

  // A flipped field flows the other way, so the split swaps the roles of the
  // two sides on the way down, the same swap type equivalence performs.
  // CHECK-LABEL: firrtl.module @Flip
  // CHECK-NEXT:    firrtl.layerblock @DV {
  // CHECK-NEXT:      %a_DV = firrtl.wire : !firrtl.bundle<v flip: uint<8>>
  // CHECK-NEXT:      %b_DV = firrtl.wire : !firrtl.bundle<v flip: uint<8>>
  // CHECK-NEXT:      firrtl.connect %b_DV, %a_DV
  firrtl.module @Flip() {
    %a = firrtl.wire : !firrtl.bundle<v flip: colored<uint<8>, @DV>>
    %b = firrtl.wire : !firrtl.bundle<v flip: colored<uint<8>, @DV>>
    firrtl.connect %b, %a : !firrtl.bundle<v flip: colored<uint<8>, @DV>>, !firrtl.bundle<v flip: colored<uint<8>, @DV>>
  }

  // A statement that reads colored data only happens where that data exists, so
  // it moves into the block too.
  // CHECK-LABEL: firrtl.module @Statement
  // CHECK-NEXT:    firrtl.layerblock @DV {
  // CHECK-NEXT:      %w_DV = firrtl.wire : !firrtl.uint<8>
  // CHECK-NEXT:      firrtl.printf %clock, %cond, "w = %x" (%w_DV)
  firrtl.module @Statement(in %clock: !firrtl.clock, in %cond: !firrtl.uint<1>) {
    %w = firrtl.wire : !firrtl.colored<uint<8>, @DV>
    firrtl.printf %clock, %cond, "w = %x"(%w) : !firrtl.clock, !firrtl.uint<1>, !firrtl.colored<uint<8>, @DV>
  }

  // An enum whose variants share one color is one value with one tag, and it
  // moves whole, with the tag test that reads it.
  // CHECK-LABEL: firrtl.module @Enum
  // CHECK:         firrtl.layerblock @DV {
  // CHECK-NEXT:      %e_DV = firrtl.wire : !firrtl.enum<a: uint<8>, b: uint<8>>
  // CHECK-NEXT:      %[[T:.+]] = firrtl.istag %e_DV a
  // CHECK-NEXT:      %o_DV = firrtl.wire : !firrtl.uint<1>
  // CHECK-NEXT:      firrtl.matchingconnect %o_DV, %[[T]]
  firrtl.module @Enum() {
    %e = firrtl.wire : !firrtl.enum<a: colored<uint<8>, @DV>, b: colored<uint<8>, @DV>>
    %t = firrtl.istag %e a : !firrtl.enum<a: colored<uint<8>, @DV>, b: colored<uint<8>, @DV>>
    %o = firrtl.wire : !firrtl.colored<uint<1>, @DV>
    firrtl.matchingconnect %o, %t : !firrtl.colored<uint<1>, @DV>
  }

  // A layerblock the user wrote colors what is in it, so its contents join
  // the one block the pass keeps for that layer: next to the parts of
  // declarations colored by type, which it can then read, and around the
  // blocks of deeper colors.
  // CHECK-LABEL: firrtl.module @UserLayerBlock
  // CHECK-NEXT:    firrtl.layerblock @DV {
  // CHECK-NEXT:      %id_DV = firrtl.wire : !firrtl.uint<8>
  // CHECK-NEXT:      firrtl.connect %id_DV, %a
  // CHECK-NEXT:      %seen = firrtl.reg %clock
  // CHECK-NEXT:      firrtl.connect %seen, %id_DV
  // CHECK-NEXT:      %late_DV = firrtl.wire : !firrtl.uint<8>
  // CHECK-NEXT:      firrtl.connect %late_DV, %a
  // CHECK-NEXT:      firrtl.layerblock @DV::@Trace {
  // CHECK-NEXT:        %deep_DV_Trace = firrtl.wire : !firrtl.uint<8>
  // CHECK-NEXT:        firrtl.connect %deep_DV_Trace, %seen
  // CHECK-NEXT:        %t_DV_Trace = firrtl.node %deep_DV_Trace
  // CHECK-NEXT:      }
  // CHECK-NEXT:    }
  // CHECK-NEXT:  }
  firrtl.module @UserLayerBlock(in %clock: !firrtl.clock, in %a: !firrtl.uint<8>) {
    %id = firrtl.wire : !firrtl.colored<uint<8>, @DV>
    firrtl.connect %id, %a : !firrtl.colored<uint<8>, @DV>, !firrtl.uint<8>
    firrtl.layerblock @DV {
      %seen = firrtl.reg %clock : !firrtl.clock, !firrtl.uint<8>
      firrtl.connect %seen, %id : !firrtl.uint<8>, !firrtl.colored<uint<8>, @DV>
      %deep = firrtl.wire : !firrtl.colored<uint<8>, @DV::@Trace>
      firrtl.connect %deep, %seen : !firrtl.colored<uint<8>, @DV::@Trace>, !firrtl.uint<8>
      firrtl.layerblock @DV::@Trace {
        %t = firrtl.node %deep : !firrtl.colored<uint<8>, @DV::@Trace>
      }
    }
    %late = firrtl.wire : !firrtl.colored<uint<8>, @DV>
    firrtl.connect %late, %a : !firrtl.colored<uint<8>, @DV>, !firrtl.uint<8>
  }

  // A declaration that lands whole in one layerblock is still one
  // declaration, so it keeps its inner symbol and its annotations.
  // CHECK-LABEL: firrtl.module @Kept
  // CHECK-NEXT:    firrtl.layerblock @DV {
  // CHECK-NEXT:      %c_DV = firrtl.wire sym @keep {annotations = [{class = "my.Anno"}]} : !firrtl.uint<8>
  firrtl.module @Kept() {
    %c = firrtl.wire sym @keep {annotations = [{class = "my.Anno"}]} : !firrtl.colored<uint<8>, @DV>
  }

  // A memory whose data has one color moves whole into the block of that
  // color, with its ports, as a register does.  It keeps its name, which the
  // modules it is lowered to are named after.
  // CHECK-LABEL: firrtl.module @Memory
  // CHECK-NEXT:    firrtl.layerblock @DV {
  // CHECK-NEXT:      %m_r = firrtl.mem {{.*}}name = "m"{{.*}} : !firrtl.bundle<addr: uint<2>, en: uint<1>, clk: clock, data flip: uint<8>>
  // CHECK-NEXT:      %[[A:.+]] = firrtl.subfield %m_r[addr]
  // CHECK-NEXT:      firrtl.connect %[[A]], %a
  // CHECK:           %[[D:.+]] = firrtl.subfield %m_r[data]
  // CHECK-NEXT:      %n_DV = firrtl.node %[[D]] : !firrtl.uint<8>
  firrtl.module @Memory(in %clock: !firrtl.clock, in %a: !firrtl.uint<2>, in %en: !firrtl.uint<1>) {
    %m_r = firrtl.mem Undefined {depth = 4 : i64, name = "m", portNames = ["r"], readLatency = 1 : i32, writeLatency = 1 : i32} : !firrtl.bundle<addr: colored<uint<2>, @DV>, en: colored<uint<1>, @DV>, clk: colored<clock, @DV>, data flip: colored<uint<8>, @DV>>
    %0 = firrtl.subfield %m_r[addr] : !firrtl.bundle<addr: colored<uint<2>, @DV>, en: colored<uint<1>, @DV>, clk: colored<clock, @DV>, data flip: colored<uint<8>, @DV>>
    firrtl.connect %0, %a : !firrtl.colored<uint<2>, @DV>, !firrtl.uint<2>
    %1 = firrtl.subfield %m_r[en] : !firrtl.bundle<addr: colored<uint<2>, @DV>, en: colored<uint<1>, @DV>, clk: colored<clock, @DV>, data flip: colored<uint<8>, @DV>>
    firrtl.connect %1, %en : !firrtl.colored<uint<1>, @DV>, !firrtl.uint<1>
    %2 = firrtl.subfield %m_r[clk] : !firrtl.bundle<addr: colored<uint<2>, @DV>, en: colored<uint<1>, @DV>, clk: colored<clock, @DV>, data flip: colored<uint<8>, @DV>>
    firrtl.connect %2, %clock : !firrtl.colored<clock, @DV>, !firrtl.clock
    %3 = firrtl.subfield %m_r[data] : !firrtl.bundle<addr: colored<uint<2>, @DV>, en: colored<uint<1>, @DV>, clk: colored<clock, @DV>, data flip: colored<uint<8>, @DV>>
    %n = firrtl.node %3 : !firrtl.colored<uint<8>, @DV>
  }

  // An expression moved into a layerblock takes what reads it along: a
  // statement, and a node.
  // CHECK-LABEL: firrtl.module @Expression
  // CHECK-NEXT:    firrtl.layerblock @DV {
  // CHECK-NEXT:      %c_DV = firrtl.wire : !firrtl.uint<8>
  // CHECK-NEXT:      %[[SUM:.+]] = firrtl.add %c_DV, %x
  // CHECK-NEXT:      firrtl.printf %clock, %en, "v=%d" (%[[SUM]])
  // CHECK-NEXT:      %n_DV = firrtl.node %[[SUM]] : !firrtl.uint<9>
  firrtl.module @Expression(in %clock: !firrtl.clock, in %en: !firrtl.uint<1>, in %x: !firrtl.uint<8>) {
    %c = firrtl.wire : !firrtl.colored<uint<8>, @DV>
    %sum = firrtl.add %c, %x : (!firrtl.colored<uint<8>, @DV>, !firrtl.uint<8>) -> !firrtl.colored<uint<9>, @DV>
    firrtl.printf %clock, %en, "v=%d"(%sum) : !firrtl.clock, !firrtl.uint<1>, !firrtl.colored<uint<9>, @DV>
    %n = firrtl.node %sum : !firrtl.colored<uint<9>, @DV>
  }

  // A register is clocked by the part of a colored clock, whether the
  // register is colored by its type or by the layerblock it is declared in.
  // CHECK-LABEL: firrtl.module @ColoredClock
  // CHECK-NEXT:    firrtl.layerblock @DV {
  // CHECK-NEXT:      %ck_DV = firrtl.wire : !firrtl.clock
  // CHECK-NEXT:      %r_DV = firrtl.reg %ck_DV : !firrtl.clock, !firrtl.uint<8>
  // CHECK-NEXT:      %q = firrtl.reg %ck_DV : !firrtl.clock, !firrtl.uint<8>
  firrtl.module @ColoredClock() {
    %ck = firrtl.wire : !firrtl.colored<clock, @DV>
    %r = firrtl.reg %ck : !firrtl.colored<clock, @DV>, !firrtl.colored<uint<8>, @DV>
    firrtl.layerblock @DV {
      %q = firrtl.reg %ck : !firrtl.colored<clock, @DV>, !firrtl.uint<8>
    }
  }

  // An uncolored register in a layerblock, clocked by a colored clock, is
  // read by ordinary expressions there.
  // CHECK-LABEL: firrtl.module @LayerBlockRegister
  // CHECK-NEXT:    firrtl.layerblock @DV {
  // CHECK-NEXT:      %ck_DV = firrtl.wire : !firrtl.clock
  // CHECK-NEXT:      %r = firrtl.reg %ck_DV : !firrtl.clock, !firrtl.uint<8>
  // CHECK-NEXT:      %[[SUM:.+]] = firrtl.add %r, %a
  // CHECK-NEXT:      %n = firrtl.node %[[SUM]] : !firrtl.uint<9>
  firrtl.module @LayerBlockRegister(in %a: !firrtl.uint<8>) {
    %ck = firrtl.wire : !firrtl.colored<clock, @DV>
    firrtl.layerblock @DV {
      %r = firrtl.reg %ck : !firrtl.colored<clock, @DV>, !firrtl.uint<8>
      %sum = firrtl.add %r, %a : (!firrtl.uint<8>, !firrtl.uint<8>) -> !firrtl.uint<9>
      %n = firrtl.node %sum : !firrtl.uint<9>
    }
  }

  // A register colored deeper than its reset value takes the value whole.
  // CHECK-LABEL: firrtl.module @ResetGain
  // CHECK-NEXT:    firrtl.layerblock @DV {
  // CHECK-NEXT:      %init_DV = firrtl.wire : !firrtl.uint<8>
  // CHECK-NEXT:      firrtl.layerblock @DV::@Trace {
  // CHECK-NEXT:        %r_DV_Trace = firrtl.regreset %clock, %reset, %init_DV
  firrtl.module @ResetGain(in %clock: !firrtl.clock, in %reset: !firrtl.uint<1>) {
    %init = firrtl.wire : !firrtl.colored<uint<8>, @DV>
    %r = firrtl.regreset %clock, %reset, %init : !firrtl.clock, !firrtl.uint<1>, !firrtl.colored<uint<8>, @DV>, !firrtl.colored<uint<8>, @DV::@Trace>
  }

  // A field of an expression that was moved whole is read where it went.
  // CHECK-LABEL: firrtl.module @FieldOfExpression
  // CHECK:         firrtl.layerblock @DV {
  // CHECK:           %[[MUX:.+]] = firrtl.mux(%sel, %a_DV, %b_DV)
  // CHECK-NEXT:      %[[X:.+]] = firrtl.subfield %[[MUX]][x]
  // CHECK-NEXT:      %n_DV = firrtl.node %[[X]] : !firrtl.uint<8>
  firrtl.module @FieldOfExpression(in %sel: !firrtl.uint<1>) {
    %a = firrtl.wire : !firrtl.bundle<x: colored<uint<8>, @DV>, y: colored<uint<8>, @DV>>
    %b = firrtl.wire : !firrtl.bundle<x: colored<uint<8>, @DV>, y: colored<uint<8>, @DV>>
    %m = firrtl.mux(%sel, %a, %b) : (!firrtl.uint<1>, !firrtl.bundle<x: colored<uint<8>, @DV>, y: colored<uint<8>, @DV>>, !firrtl.bundle<x: colored<uint<8>, @DV>, y: colored<uint<8>, @DV>>) -> !firrtl.bundle<x: colored<uint<8>, @DV>, y: colored<uint<8>, @DV>>
    %f = firrtl.subfield %m[x] : !firrtl.bundle<x: colored<uint<8>, @DV>, y: colored<uint<8>, @DV>>
    %n = firrtl.node %f : !firrtl.colored<uint<8>, @DV>
  }

  // A connect through a subaccess lands with the vector it writes.
  // CHECK-LABEL: firrtl.module @SubaccessWrite
  // CHECK:           firrtl.layerblock @DV::@Trace {
  // CHECK-NEXT:        %vec_DV_Trace = firrtl.wire
  // CHECK-NEXT:        %[[E:.+]] = firrtl.subaccess %vec_DV_Trace[%i_DV]
  // CHECK-NEXT:        firrtl.connect %[[E]], %v_DV
  firrtl.module @SubaccessWrite() {
    %v = firrtl.wire : !firrtl.colored<uint<8>, @DV>
    %i = firrtl.wire : !firrtl.colored<uint<2>, @DV>
    %vec = firrtl.wire : !firrtl.vector<colored<uint<8>, @DV::@Trace>, 4>
    %e = firrtl.subaccess %vec[%i] : !firrtl.vector<colored<uint<8>, @DV::@Trace>, 4>, !firrtl.colored<uint<2>, @DV>
    firrtl.connect %e, %v : !firrtl.colored<uint<8>, @DV::@Trace>, !firrtl.colored<uint<8>, @DV>
  }

  // A declaration with no name is not given one.
  // CHECK-LABEL: firrtl.module @Nameless
  // CHECK-NEXT:    firrtl.layerblock @DV {
  // CHECK-NEXT:      %{{[0-9]+}} = firrtl.wire : !firrtl.uint<8>
  firrtl.module @Nameless() {
    %0 = firrtl.wire : !firrtl.colored<uint<8>, @DV>
  }
}
