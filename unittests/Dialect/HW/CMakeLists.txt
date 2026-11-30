add_circt_unittest(CIRCTHWTests
  GraphFixture.cpp
  HWModuleTest.cpp
  InstanceGraphTest.cpp
  InnerRefUserMapTest.cpp
  InstancePathTest.cpp
  MaterializerTest.cpp
  PortConverterTest.cpp
  TypesTest.cpp
)

target_link_libraries(CIRCTHWTests
  PRIVATE
  CIRCTHW
  CIRCTCAPIHW
)
