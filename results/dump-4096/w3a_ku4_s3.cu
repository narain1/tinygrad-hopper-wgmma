typedef unsigned int uint;
#define INFINITY (__int_as_float(0x7f800000))
#define NAN (__int_as_float(0x7fffffff))
template <class T, class F> __device__ __forceinline__ T tg_bitcast(F v) { union U { F f; T t; }; U u; u.f = v; return u.t; }
#include <cuda_bf16.h>
__device__ __forceinline__ unsigned long tg_wgmma_desc(void* p, int lead, int stride){ unsigned int a=(unsigned int)__cvta_generic_to_shared(p); unsigned long d=(((unsigned long)a&0x3FFFF)>>4); d|=(((unsigned long)lead&0x3FFFF)>>4)<<16; d|=(((unsigned long)stride&0x3FFFF)>>4)<<32; d|=1UL<<62; return d; }
__device__ __forceinline__ void tg_wgmma_m64n256k64_bf16_f32(float* d, void* a, void* b, int scale_d) {
  unsigned long da=tg_wgmma_desc(a,16,1024); unsigned long db=tg_wgmma_desc(b,16,1024);
  _Pragma("unroll") for(int i=0;i<128;i++) asm volatile("" : "+f"(d[i]) :: "memory");
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %130, 0;\nwgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %129, %128, p, 1, 1, 0, 0;\n}" : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),"+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),"+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),"+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),"+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95]),"+f"(d[96]),"+f"(d[97]),"+f"(d[98]),"+f"(d[99]),"+f"(d[100]),"+f"(d[101]),"+f"(d[102]),"+f"(d[103]),"+f"(d[104]),"+f"(d[105]),"+f"(d[106]),"+f"(d[107]),"+f"(d[108]),"+f"(d[109]),"+f"(d[110]),"+f"(d[111]),"+f"(d[112]),"+f"(d[113]),"+f"(d[114]),"+f"(d[115]),"+f"(d[116]),"+f"(d[117]),"+f"(d[118]),"+f"(d[119]),"+f"(d[120]),"+f"(d[121]),"+f"(d[122]),"+f"(d[123]),"+f"(d[124]),"+f"(d[125]),"+f"(d[126]),"+f"(d[127]) : "l"(db+0), "l"(da+0), "r"(scale_d));
  asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %129, %128, 1, 1, 1, 0, 0;" : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),"+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),"+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),"+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),"+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95]),"+f"(d[96]),"+f"(d[97]),"+f"(d[98]),"+f"(d[99]),"+f"(d[100]),"+f"(d[101]),"+f"(d[102]),"+f"(d[103]),"+f"(d[104]),"+f"(d[105]),"+f"(d[106]),"+f"(d[107]),"+f"(d[108]),"+f"(d[109]),"+f"(d[110]),"+f"(d[111]),"+f"(d[112]),"+f"(d[113]),"+f"(d[114]),"+f"(d[115]),"+f"(d[116]),"+f"(d[117]),"+f"(d[118]),"+f"(d[119]),"+f"(d[120]),"+f"(d[121]),"+f"(d[122]),"+f"(d[123]),"+f"(d[124]),"+f"(d[125]),"+f"(d[126]),"+f"(d[127]) : "l"(db+2), "l"(da+2));
  asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %129, %128, 1, 1, 1, 0, 0;" : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),"+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),"+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),"+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),"+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95]),"+f"(d[96]),"+f"(d[97]),"+f"(d[98]),"+f"(d[99]),"+f"(d[100]),"+f"(d[101]),"+f"(d[102]),"+f"(d[103]),"+f"(d[104]),"+f"(d[105]),"+f"(d[106]),"+f"(d[107]),"+f"(d[108]),"+f"(d[109]),"+f"(d[110]),"+f"(d[111]),"+f"(d[112]),"+f"(d[113]),"+f"(d[114]),"+f"(d[115]),"+f"(d[116]),"+f"(d[117]),"+f"(d[118]),"+f"(d[119]),"+f"(d[120]),"+f"(d[121]),"+f"(d[122]),"+f"(d[123]),"+f"(d[124]),"+f"(d[125]),"+f"(d[126]),"+f"(d[127]) : "l"(db+4), "l"(da+4));
  asm volatile("wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127}, %129, %128, 1, 1, 1, 0, 0;" : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),"+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),"+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),"+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),"+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),"+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),"+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),"+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95]),"+f"(d[96]),"+f"(d[97]),"+f"(d[98]),"+f"(d[99]),"+f"(d[100]),"+f"(d[101]),"+f"(d[102]),"+f"(d[103]),"+f"(d[104]),"+f"(d[105]),"+f"(d[106]),"+f"(d[107]),"+f"(d[108]),"+f"(d[109]),"+f"(d[110]),"+f"(d[111]),"+f"(d[112]),"+f"(d[113]),"+f"(d[114]),"+f"(d[115]),"+f"(d[116]),"+f"(d[117]),"+f"(d[118]),"+f"(d[119]),"+f"(d[120]),"+f"(d[121]),"+f"(d[122]),"+f"(d[123]),"+f"(d[124]),"+f"(d[125]),"+f"(d[126]),"+f"(d[127]) : "l"(db+6), "l"(da+6));
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
  _Pragma("unroll") for(int i=0;i<128;i++) asm volatile("" : "+f"(d[i]) :: "memory");
}
extern "C" __global__ void __launch_bounds__(384) hopper_4096_ws_c2_s3_n256_sm128_g16x8_tmast_csn128_hil_ku4(nv_bfloat16* data0_16777216, unsigned char* data1_128, unsigned char* data2_128, unsigned char* data3_128, int* data4_512) {
  float buf0[128];
  extern __shared__ __align__(128) unsigned short buf1[];
  int lidx0 = threadIdx.x; /* 384 */
  bool alu0 = (lidx0==0);
  if(alu0) { asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"((unsigned)__cvta_generic_to_shared((buf1+90112))) : "memory"); }
  if(alu0) { asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"((unsigned)__cvta_generic_to_shared((buf1+90116))) : "memory"); }
  if(alu0) { asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"((unsigned)__cvta_generic_to_shared((buf1+90120))) : "memory"); }
  if(alu0) { asm volatile("mbarrier.init.shared::cta.b64 [%0], 2;" :: "r"((unsigned)__cvta_generic_to_shared((buf1+90124))) : "memory"); }
  if(alu0) { asm volatile("mbarrier.init.shared::cta.b64 [%0], 2;" :: "r"((unsigned)__cvta_generic_to_shared((buf1+90128))) : "memory"); }
  if(alu0) { asm volatile("mbarrier.init.shared::cta.b64 [%0], 2;" :: "r"((unsigned)__cvta_generic_to_shared((buf1+90132))) : "memory"); }
  if(alu0) { asm volatile("fence.mbarrier_init.release.cluster; fence.proxy.async.shared::cta;" ::: "memory"); (void)(buf1+0); }
  __syncthreads();
  int alu9 = (lidx0&127);
  bool alu10 = (alu9==0);
  bool alu11 = ((127<lidx0)&alu10);
  if(alu11) { asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"((unsigned)__cvta_generic_to_shared((buf1+90124))) : "memory"); }
  if(alu11) { asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"((unsigned)__cvta_generic_to_shared((buf1+90128))) : "memory"); }
  if(alu11) { asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"((unsigned)__cvta_generic_to_shared((buf1+90132))) : "memory"); }
  for (int Lidx3 = 0; Lidx3 < 128; Lidx3++) {
    *(buf0+Lidx3) = 0.0f;
  }
  int gidx0 = blockIdx.x; /* 128 */
  int alu17 = (alu0?256:0);
  int alu18 = (gidx0<<2);
  for (int Lidx0 = 0; Lidx0 < alu17; Lidx0++) {
    int val0 = (*(data4_512+(alu18+(Lidx0>>6))));
    int alu19 = (Lidx0%3);
    int alu20 = (alu19<<2);
    { asm volatile("{ .reg .pred P; TGW7: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1; @!P bra TGW7; }" :: "r"((unsigned)__cvta_generic_to_shared((buf1+(alu20+90124)))), "r"((unsigned)(((Lidx0/3)&1))) : "memory"); }
    int alu22 = (alu20+90112);
    { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 49152;" :: "r"((unsigned)__cvta_generic_to_shared((buf1+alu22))) : "memory"); }
    int alu24 = ((Lidx0&63)<<6);
    { asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {0, %3, %4}], [%2];" :: "r"((unsigned)__cvta_generic_to_shared((buf1+(alu19<<13)))), "l"((unsigned long)((data1_128+0))), "r"((unsigned)__cvta_generic_to_shared((buf1+alu22))), "r"((int)(((val0>>16)<<7))), "r"((int)(alu24)/64) : "memory"); }
    { asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {0, %3, %4}], [%2];" :: "r"((unsigned)__cvta_generic_to_shared((buf1+((alu19<<14)+24576)))), "l"((unsigned long)((data2_128+0))), "r"((unsigned)__cvta_generic_to_shared((buf1+alu22))), "r"((int)(((val0&65535)<<8))), "r"((int)(alu24)/64) : "memory"); }
  }
  int alu28 = ((lidx0<128)?0:4);
  int alu29 = (lidx0>>7);
  int alu30 = (alu29<<12);
  for (int Lidx1 = 0; Lidx1 < alu28; Lidx1++) {
    for (int Lidx2 = 0; Lidx2 < 16; Lidx2++) {
      int alu31 = (Lidx1+Lidx2);
      int alu32 = (alu31%3);
      int alu33 = (alu32<<2);
      int alu34 = (alu33+90112);
      int alu35 = (alu31+(alu31/3));
      { asm volatile("{ .reg .pred P; TGW8: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1; @!P bra TGW8; }" :: "r"((unsigned)__cvta_generic_to_shared((buf1+alu34))), "r"((unsigned)((alu35&1))) : "memory"); }
      int alu37 = (alu30+(alu32<<13)+-4096);
      int alu38 = ((alu32<<14)+24576);
      tg_wgmma_m64n256k64_bf16_f32((buf0+0), (buf1+alu37), (buf1+alu38), ((int)((Lidx2!=0))));
      int alu40 = (alu33+90124);
      if(alu10) { asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"((unsigned)__cvta_generic_to_shared((buf1+alu40))) : "memory"); }
      int alu42 = (alu31+1);
      int alu43 = (alu42%3);
      int alu44 = (alu43<<2);
      { asm volatile("{ .reg .pred P; TGW9: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1; @!P bra TGW9; }" :: "r"((unsigned)__cvta_generic_to_shared((buf1+(alu44+90112)))), "r"((unsigned)(((alu31+(alu42/3))&1))) : "memory"); }
      tg_wgmma_m64n256k64_bf16_f32((buf0+0), (buf1+(alu30+(alu43<<13)+-4096)), (buf1+((alu43<<14)+24576)), 1);
      if(alu10) { asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"((unsigned)__cvta_generic_to_shared((buf1+(alu44+90124)))) : "memory"); }
      int alu48 = (alu31+2);
      int alu49 = (alu48%3);
      int alu50 = (alu49<<2);
      { asm volatile("{ .reg .pred P; TGW10: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1; @!P bra TGW10; }" :: "r"((unsigned)__cvta_generic_to_shared((buf1+(alu50+90112)))), "r"((unsigned)(((alu31+(alu48/3))&1))) : "memory"); }
      tg_wgmma_m64n256k64_bf16_f32((buf0+0), (buf1+(alu30+(alu49<<13)+-4096)), (buf1+((alu49<<14)+24576)), 1);
      if(alu10) { asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"((unsigned)__cvta_generic_to_shared((buf1+(alu50+90124)))) : "memory"); }
      { asm volatile("{ .reg .pred P; TGW11: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1; @!P bra TGW11; }" :: "r"((unsigned)__cvta_generic_to_shared((buf1+alu34))), "r"((unsigned)(((alu35+1)&1))) : "memory"); }
      tg_wgmma_m64n256k64_bf16_f32((buf0+0), (buf1+alu37), (buf1+alu38), 1);
      if(alu10) { asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"((unsigned)__cvta_generic_to_shared((buf1+alu40))) : "memory"); }
    }
    int val1 = (*(data4_512+(alu18+Lidx1)));
    { float* d=(buf0+0); unsigned base=(unsigned)__cvta_generic_to_shared((buf1+((alu29<<13)+65536))); int tid=(int)(alu9), lane=tid%32, warp=tid/32, bar=(int)((alu29+-1))+1; int mi=lane/8, r=warp*16+(mi&1)*8+(lane&7); _Pragma("unroll") for(int ch=0; ch<2; ch++){ if(tid==0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory"); asm volatile("bar.sync %0, 128;" :: "r"(bar) : "memory"); _Pragma("unroll") for(int w=0; w<8; w++){ int c=w*16+(mi>>1)*8, dw=(ch*8+w)*8; unsigned addr=base+(c/64)*8192+r*128+((((c%64)/8)^(r&7))<<4); __nv_bfloat162 v0=__floats2bfloat162_rn(d[dw+0],d[dw+1]), v1=__floats2bfloat162_rn(d[dw+2],d[dw+3]), v2=__floats2bfloat162_rn(d[dw+4],d[dw+5]), v3=__floats2bfloat162_rn(d[dw+6],d[dw+7]); asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1, %2, %3, %4};" :: "r"(addr), "r"(*(unsigned*)&v0), "r"(*(unsigned*)&v1), "r"(*(unsigned*)&v2), "r"(*(unsigned*)&v3) : "memory"); } asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); asm volatile("bar.sync %0, 128;" :: "r"(bar) : "memory"); if(tid==0){ asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {0, %2, %3}], [%1];" :: "l"((unsigned long)((data3_128+0))), "r"(base), "r"((int)(((alu29<<6)+((val1>>16)<<7)+-64))), "r"((int)(((val1&65535)<<8))/64+ch*2) : "memory"); asm volatile("cp.async.bulk.commit_group;" ::: "memory"); } } }
  }
  if(alu11) { asm volatile("cp.async.bulk.wait_group 0;" ::: "memory"); (void)(buf1+0); (void)(data0_16777216+0); }
}