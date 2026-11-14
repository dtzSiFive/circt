// RUN: circt-opt --pass-pipeline='builtin.module(firrtl.circuit(firrtl.module(firrtl-split-memory-colors)))' %s | FileCheck %s

firrtl.circuit "Mixed" {
  firrtl.layer @DV bind {
    firrtl.layer @Trace bind {}
  }

  // A memory whose data has an uncolored and a colored field becomes two
  // memories.  The uncolored one is the memory the design has without the
  // colored field, so it keeps the name, the symbol and the annotations; the
  // colored one is named after its color.  Each part's address is driven
  // where the memory's was, a connect of data of both parts is split, and a
  // field of the data that lies in one part is that part's field.
  // CHECK-LABEL: firrtl.module @Mixed
  // CHECK-NEXT:    %m_w = firrtl.mem sym @sym {{.*}}annotations = [{class = "a"}]{{.*}}name = "m"{{.*}} : !firrtl.bundle<addr: uint<4>, en: uint<1>, clk: clock, data: bundle<x: uint<8>>, mask: bundle<x: uint<1>>>
  // CHECK-NEXT:    %m_DV_w = firrtl.mem {{.*}}name = "m_DV"{{.*}} : !firrtl.bundle<addr: colored<uint<4>, @DV>, en: colored<uint<1>, @DV>, clk: colored<clock, @DV>, data: bundle<y: colored<uint<8>, @DV>>, mask: bundle<y: colored<uint<1>, @DV>>>
  // CHECK-NEXT:    %[[A:.+]] = firrtl.subfield %m_w[addr]
  // CHECK-NEXT:    %[[ADV:.+]] = firrtl.subfield %m_DV_w[addr]
  // CHECK-NEXT:    %[[D:.+]] = firrtl.subfield %m_w[data]
  // CHECK-NEXT:    %[[DX:.+]] = firrtl.subfield %[[D]][x]
  // CHECK-NEXT:    %[[DDV:.+]] = firrtl.subfield %m_DV_w[data]
  // CHECK-NEXT:    %[[DDVY:.+]] = firrtl.subfield %[[DDV]][y]
  // CHECK-NEXT:    %[[MDV:.+]] = firrtl.subfield %m_DV_w[mask]
  // CHECK-NEXT:    %[[MDVY:.+]] = firrtl.subfield %[[MDV]][y]
  // CHECK-NEXT:    firrtl.matchingconnect %[[A]], %addr : !firrtl.uint<4>
  // CHECK-NEXT:    firrtl.connect %[[ADV]], %addr : !firrtl.colored<uint<4>, @DV>, !firrtl.uint<4>
  // CHECK-NEXT:    %[[INX:.+]] = firrtl.subfield %in[x]
  // CHECK-NEXT:    firrtl.matchingconnect %[[DX]], %[[INX]] : !firrtl.uint<8>
  // CHECK-NEXT:    %[[INY:.+]] = firrtl.subfield %in[y]
  // CHECK-NEXT:    firrtl.matchingconnect %[[DDVY]], %[[INY]] : !firrtl.colored<uint<8>, @DV>
  // CHECK-NEXT:    firrtl.matchingconnect %[[MDVY]], %y : !firrtl.colored<uint<1>, @DV>
  // CHECK-NEXT:  }
  firrtl.module @Mixed(in %addr: !firrtl.uint<4>, in %in: !firrtl.bundle<x: uint<8>, y: colored<uint<8>, @DV>>, in %y: !firrtl.colored<uint<1>, @DV>) {
    %m_w = firrtl.mem sym @sym Undefined {annotations = [{class = "a"}], depth = 16 : i64, name = "m", portNames = ["w"], readLatency = 1 : i32, writeLatency = 1 : i32} : !firrtl.bundle<addr: uint<4>, en: uint<1>, clk: clock, data: bundle<x: uint<8>, y: colored<uint<8>, @DV>>, mask: bundle<x: uint<1>, y: colored<uint<1>, @DV>>>
    %a = firrtl.subfield %m_w[addr] : !firrtl.bundle<addr: uint<4>, en: uint<1>, clk: clock, data: bundle<x: uint<8>, y: colored<uint<8>, @DV>>, mask: bundle<x: uint<1>, y: colored<uint<1>, @DV>>>
    firrtl.matchingconnect %a, %addr : !firrtl.uint<4>
    %d = firrtl.subfield %m_w[data] : !firrtl.bundle<addr: uint<4>, en: uint<1>, clk: clock, data: bundle<x: uint<8>, y: colored<uint<8>, @DV>>, mask: bundle<x: uint<1>, y: colored<uint<1>, @DV>>>
    firrtl.matchingconnect %d, %in : !firrtl.bundle<x: uint<8>, y: colored<uint<8>, @DV>>
    %mask = firrtl.subfield %m_w[mask] : !firrtl.bundle<addr: uint<4>, en: uint<1>, clk: clock, data: bundle<x: uint<8>, y: colored<uint<8>, @DV>>, mask: bundle<x: uint<1>, y: colored<uint<1>, @DV>>>
    %mask_y = firrtl.subfield %mask[y] : !firrtl.bundle<x: uint<1>, y: colored<uint<1>, @DV>>
    firrtl.matchingconnect %mask_y, %y : !firrtl.colored<uint<1>, @DV>
  }

  // Invalidating the data invalidates each part's share whole.
  // CHECK-LABEL: firrtl.module @Invalid
  // CHECK:         %[[D:.+]] = firrtl.subfield %m_w[data]
  // CHECK:         %[[DDV:.+]] = firrtl.subfield %m_DV_w[data]
  // CHECK:         %[[I:.+]] = firrtl.invalidvalue : !firrtl.bundle<x: uint<8>>
  // CHECK-NEXT:    firrtl.matchingconnect %[[D]], %[[I]]
  // CHECK-NEXT:    %[[IDV:.+]] = firrtl.invalidvalue : !firrtl.bundle<y: colored<uint<8>, @DV>>
  // CHECK-NEXT:    firrtl.matchingconnect %[[DDV]], %[[IDV]]
  firrtl.module @Invalid() {
    %invalid = firrtl.invalidvalue : !firrtl.bundle<x: uint<8>, y: colored<uint<8>, @DV>>
    %m_w = firrtl.mem Undefined {depth = 16 : i64, name = "m", portNames = ["w"], readLatency = 1 : i32, writeLatency = 1 : i32} : !firrtl.bundle<addr: uint<4>, en: uint<1>, clk: clock, data: bundle<x: uint<8>, y: colored<uint<8>, @DV>>, mask: bundle<x: uint<1>, y: colored<uint<1>, @DV>>>
    %d = firrtl.subfield %m_w[data] : !firrtl.bundle<addr: uint<4>, en: uint<1>, clk: clock, data: bundle<x: uint<8>, y: colored<uint<8>, @DV>>, mask: bundle<x: uint<1>, y: colored<uint<1>, @DV>>>
    firrtl.matchingconnect %d, %invalid : !firrtl.bundle<x: uint<8>, y: colored<uint<8>, @DV>>
  }

  // With no uncolored field, the part of the floor color keeps the identity,
  // and each deeper part is named after its color.
  // CHECK-LABEL: firrtl.module @Nested
  // CHECK-NEXT:    %m_r = firrtl.mem {{.*}}name = "m"{{.*}} : !firrtl.bundle<addr: colored<uint<4>, @DV>, en: colored<uint<1>, @DV>, clk: colored<clock, @DV>, data flip: bundle<x: colored<uint<8>, @DV>>>
  // CHECK-NEXT:    %m_DV_Trace_r = firrtl.mem {{.*}}name = "m_DV_Trace"{{.*}} : !firrtl.bundle<addr: colored<uint<4>, @DV::@Trace>, en: colored<uint<1>, @DV::@Trace>, clk: colored<clock, @DV::@Trace>, data flip: bundle<y: colored<uint<8>, @DV::@Trace>>>
  firrtl.module @Nested() {
    %m_r = firrtl.mem Undefined {depth = 16 : i64, name = "m", portNames = ["r"], readLatency = 1 : i32, writeLatency = 1 : i32} : !firrtl.bundle<addr: colored<uint<4>, @DV>, en: colored<uint<1>, @DV>, clk: colored<clock, @DV>, data flip: bundle<x: colored<uint<8>, @DV>, y: colored<uint<8>, @DV::@Trace>>>
  }
}
