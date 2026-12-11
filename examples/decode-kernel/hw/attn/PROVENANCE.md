# Provenance of the brought-in sources

Our own code, brought in on 2026-11-27 from an earlier attention study of this project at
commit `501ad121fc5e5d33ba6862bc01873af8fe499564` (its HEAD that day), by `git archive` of that
commit (its working tree was not read). SHA-256 of each file at the source commit and of
this study's copy; every copy is byte-equal except `model/config.py` (base point
`D = 64`, the adapter's and benches' parameters, a docstring header), `walkthrough.md`
(this study's sections first, the source's sections after them, its title lowered one
level, and two sentences as below), `hw/rtl/spa_dot.sv` (comments changed, no logic
changed) and `tb/op_spa/test_op_spa.py` (comments changed; no captures at `D = 64`).
In this snapshot every copy's comments were swept once more for publication (internal ids
and paths), so the copies' digests differ from the column below; no logic changed (the
hardware sources equal their originals with comments stripped).
`hw/rtl/gen/params.svh` is generated here from `model/config.py`, not brought in.

| File | SHA-256 at 501ad12 | Copy |
|---|---|---|
| `hw/fv/op_spa_props.sv` | `ebdb45e18510427264f7d22b02245ec60b1ef3b8a789ca97a9e47121eac09683` | equal |
| `hw/fv/spa_cent_props.sv` | `e30e02ae11fcd7d73322121e629223ea15bfc5effb0aa68388561f06f1a2f325` | equal |
| `hw/fv/spa_cfetch_props.sv` | `17157e39dd8a2cb70fcb507e7ea66099f305ba89d62fcc90b54441c6e831809a` | equal |
| `hw/fv/spa_dot_props.sv` | `10993fbb45db704b1c39767832ac63521ce3008933ce2095bca759278d9b2448` | equal |
| `hw/fv/spa_frames_props.sv` | `ef109c9f7ac0b6288ff4fd3845725132b0447dd3e8412abc14b64becbd7d8eea` | equal |
| `hw/fv/spa_out_props.sv` | `9318fcad099bd75e657b17842d15ce822f5ba3fdecdce6a97b81c072db2e89c8` | equal |
| `hw/fv/spa_pfetch_props.sv` | `b6e04b4124b649dcadf0db49a83db0ed538f9b917dcad0ad6aa75e39791884c9` | equal |
| `hw/fv/spa_planes_props.sv` | `b1ca8b90bd159ce88bb32625bbb15015776a19411a2387ca2696ec85553d48ef` | equal |
| `hw/fv/spa_psplit_props.sv` | `916e709909854e2c1bc8a727b26ced124d06044c718eb70e1500bc51dda6e028` | equal |
| `hw/fv/spa_rank_props.sv` | `5408a05dc060efae32569f140baeb0f88fcb1a0a3053a03183f34025912b448c` | equal |
| `hw/fv/spa_route_props.sv` | `df628c516a3f4fc5d3c33b3b95973f2eba56c4b4f98692ec955bf4d9612b6a42` | equal |
| `hw/fv/spa_sched_props.sv` | `2861a3644b690c8ed82895bb754db2a8ef4406e1d14847a6087c7759578672f3` | equal |
| `hw/fv/spa_scores_props.sv` | `c22fed3a13a7ae5a0cf289c57474c1aee1bb63723038634a161899cf942b86c7` | equal |
| `hw/fv/spa_smax_props.sv` | `1b2aeb940109cc8d0b8c92724e77dada2edf754673a7fd772d3bbe98f674b03c` | equal |
| `hw/fv/spa_smax_ref_props.sv` | `477104cf40e3544b37d2f969278ee340cd69a639fcd24f864d71f33cf90b16b6` | equal |
| `hw/fv/spa_smax_wpipe_props.sv` | `478703f40579099136fbac3430a5e18839dbc00d502af8ded1581c2f5a757b59` | equal |
| `hw/fv/spa_smax_ybuf_props.sv` | `d6754b30e6a1b484eb8666ed0c4cb69c8f417d44b63f858df834ede6c3d517fc` | equal |
| `hw/fv/spa_vacc_props.sv` | `f34ede1a864d353d19f0d234feedb981eb8e02dfc89f52bdc34df558882e52e9` | equal |
| `hw/fv/spa_vrf_props.sv` | `fa082896189590a008e2eadaec246dd276acff33eb790069824f5ba8da2ce93c` | equal |
| `hw/fv/spa_vseq_props.sv` | `3f826586e45ddafc9377889cbd0a8f5ee410cc3cc8ecf0727a4da47c1cd27dfb` | equal |
| `hw/rtl/gen/exp_rom.svh` | `fdca11a197d71675f66f818b6762db3d07352e3be4889fc40c88d7f3ac0102dc` | equal |
| `hw/rtl/gen/mp_params.svh` | `b3e3efc38d7de66a236957d40d4b62a5842489c64b9307bd30496b3fe17e4fec` | equal |
| `hw/rtl/gen/op_params.svh` | `6412e6f8b9c9878ab5682be0bf2db05ff57e890e7934f7f700dd9e6252e007d9` | equal |
| `hw/rtl/gen/params.svh` | `9690185cca7878edf416d5e9d3a80c715dbe0a087758a9a5a3237a6386dbac82` | changed: 5e51e5bd9bb3655f5f45a8f293000647174916602a50591e40953ba32a226c9e |
| `hw/rtl/op_spa.sv` | `6cdfb3cc6f53d8ca3f875bd752716ee90dd8d6f59546b7838fb1c88057ff3a8f` | equal |
| `hw/rtl/spa_bounds.sv` | `49d4f322e7bcc649fad03f5a6f0c3882adb193faa6b43fa05e00d9eae46bb13b` | equal |
| `hw/rtl/spa_cent.sv` | `d1bb25f758bd4fecd2e8bed41ef93528966f8c906faeef59a7d39fb1ea9da85e` | equal |
| `hw/rtl/spa_cfetch.sv` | `4cee5168d500d16948c638dae59e5f67a0abcda3e66f7f7ab70b93f75b684cde` | equal |
| `hw/rtl/spa_check.sv` | `f8e3e0f8441ef118dbcf2ad11e9e18dbfd3e4f19427c5b3c8b8aea2972d960e6` | equal |
| `hw/rtl/spa_deq.sv` | `0e55b86250887eb710679beaf05a198c35813949ebf6b1e7528c17a1b7f3bf5b` | equal |
| `hw/rtl/spa_dot.sv` | `02d3005f6c829ccac947236edd0d99d9dc04296ba7c9cd469b8dc7ff204dce13` | changed (comments changed): a63140704083c650ad738a65abf0bfa1656d32f7c9553d96724669efb635eb40 |
| `hw/rtl/spa_exp_rom.sv` | `22931c07bbd1c5aed8d3e854c485b8ae17fb13edf52709e526edc7e3c0a63d03` | equal |
| `hw/rtl/spa_frames.sv` | `42bc1626c73ce748597f6c41546cadb2c4670eec0a40da02d74f4dd266b56ed3` | equal |
| `hw/rtl/spa_front.sv` | `96e5f7fcebbaebcb6b66c74113bb1e0aa4318018785f97f44d73cd57349da27a` | equal |
| `hw/rtl/spa_out.sv` | `d459311755a83190496dbb6074188373b72d23c63561f7e81ce5061b1753e77a` | equal |
| `hw/rtl/spa_pfetch.sv` | `409e411c89c87b17696c676e7e355dd1d8457fae510b7efc5c4b72885a32ed69` | equal |
| `hw/rtl/spa_planes.sv` | `c5ca26326215a133934492459a3a2f403632cc7dd9f9d9bb54e107660918df07` | equal |
| `hw/rtl/spa_psplit.sv` | `052f7345ee230e19ea9a153b9173a0846caf8ba01e671c270903eeb9e0ab4b08` | equal |
| `hw/rtl/spa_qbuf.sv` | `174f7e9e1784c1e06dce92d619a3b33f8221b09ca6611e1d709b08463943ebe2` | equal |
| `hw/rtl/spa_rank.sv` | `06c471627ee9a1da91f9b3310b1fa0fccba83217ec6e53f14d33f01a38b07cf1` | equal |
| `hw/rtl/spa_rl.sv` | `936c19c710e033ba92c412eb7edeb3e8ef824009d6f378f649edb120cb5f1694` | equal |
| `hw/rtl/spa_route.sv` | `e784ee10c6d5bde4a6da71206dcab15c44e8ddd634519ef00f440ffd83cef358` | equal |
| `hw/rtl/spa_sched.sv` | `6e49c499332e118562d680bb482778ba7734fad4ac789adcfbdb4ab51f383595` | equal |
| `hw/rtl/spa_scores.sv` | `f51330a3b417d7571309d9eee9797f846b679011c1ae0866d77540d9b8024a56` | equal |
| `hw/rtl/spa_select.sv` | `7fb0c68575e2fa468a06f0ea6037794e20a0563d0f03d6329b3f762076765743` | equal |
| `hw/rtl/spa_smax_ref.sv` | `ba5730beefd2c82d2b349b16b785576c5c10456df0cff93891597947058083c8` | equal |
| `hw/rtl/spa_smax.sv` | `6ee3c6b3c936a7ccc78890b91d68dea609fc1e3abb436f31bff42017e6a81319` | equal |
| `hw/rtl/spa_smax_wpipe.sv` | `dba8287a7a4c1ef46d6a954cdad2b2262da67dc5f5fe9aaeddd861ac54f7255c` | equal |
| `hw/rtl/spa_smax_ybuf.sv` | `0f8f7c2a876ce64cb672411bff630ac01b0d43e31870ac8cc328831c0acdda52` | equal |
| `hw/rtl/spa_vacc.sv` | `c0af7989eaacee263b099212e8787238db4b478f24b63515a054f93cba54acfc` | equal |
| `hw/rtl/spa_vmul.sv` | `283f43cfcad929367969ec99c1b4c9d029bb9197c1c8ee1e51795a4852d38935` | equal |
| `hw/rtl/spa_vrf.sv` | `c5db02ced87c87544e52362c02df69d836de13fe821795a7b6e3d217d5300111` | equal |
| `hw/rtl/spa_vseq.sv` | `2969461549d8ac656b0a15c7c51e68cf59fe4f3a6d01145e6acc6f844567bd1e` | equal |
| `model/config.py` | `fb3d833648bc29e37ea7b99d2f02c2f6d1327b8356419382140c24de8caaddfb` | changed: 2d1369f38080a06e570ecb269d127cbd71e8e06ab9ca3eb07b6e726e4246fe80 |
| `model/gen_exp_rom.py` | `b5172a1c393d28bb522c530844f500d031175ebe3796bb8055960db1f372ae95` | equal |
| `model/op_spa.py` | `85007eeaa0b47182ffab0f9be71dbab66b943a63b5697cbd862931e88fba3214` | equal |
| `model/spa.py` | `e7bd3ba768f04afa74b7dcd4300a1291aacbf36dcf09ac2280a046e0eb94f24a` | equal |
| `model/spa_ref.py` | `d3a214b104ae7341899c7cef9665afe68b7bb78d08a7ab602abd9e49071937cd` | equal |
| `model/tbkit.py` | `5cb6e20f24cf0d6b669cc9ef25ba9e397191aa610161d4a7fbb82e8ab43ae420` | equal |
| `model/test_gen_exp_rom.py` | `47ed1a9a48bf79cf154c00a66a9de2635a06217a7083a07c7d012871ed1e04da` | equal |
| `model/test_op_spa.py` | `f37c4667b9ae714674c90e51f24c5c2463802fa84503161f82e9f10bce30da53` | equal |
| `model/test_spa_ref.py` | `da5832291bf355e15414ba08737baf6fb9f5b98cbe6fef304870b1282d64dae8` | equal |
| `tb/op_spa/phases.py` | `59b1c2c4477b932f7345c7829b2013a22ae0a96734672f8623955556373606f0` | equal |
| `tb/op_spa/test_op_spa.py` | `b0457ba1bcce1f7ebd6b9766c2b4435386547f60a2b4145c283f1c1ad92fd576` | changed (comments changed; no captures at D = 64): ce8b2dae0d317cbe18f80aca40dfc8e5144dc4c8d89d8933bf3bbae7eaa148da |
| `tb/spa_bounds/test_spa_bounds.py` | `bb6f2048baa91ff1260914a49f612d9496eb7a48876e7c1d79a74c41bc1bb180` | equal |
| `tb/spa_cent/test_spa_cent.py` | `b58598f01c304d593e7639a6a9869bb1f13be6b3a68d8a6202ea20875f2f5aa7` | equal |
| `tb/spa_cfetch/test_spa_cfetch.py` | `b30b0ee64b765f9f3aee3b14858885a1b00fdea03efe316217124cf33f4a507b` | equal |
| `tb/spa_check/test_spa_check.py` | `b962119282a3404adbbd114849eb7eba99e4daac4f90d4ef741435068c3830ec` | equal |
| `tb/spa_deq/test_spa_deq.py` | `b50b6515ee00d514b8d7a8532dafba623947f50214926f95a652073bf3eeea8d` | equal |
| `tb/spa_dot/test_spa_dot.py` | `97d1b3404ab1cd39aad7e192f60f2720e5c247047e8e188bc0fe01783aa137c6` | equal |
| `tb/spa_exp_rom/test_spa_exp_rom.py` | `87f1232626fe446e62b15eb41b63aece5f95ae723e0b3c4224139519a3ae654d` | equal |
| `tb/spa_frames/test_spa_frames.py` | `7ca882b58d149401a77aec9018f21a67ee227440c890550c9f0cbf87197f311b` | equal |
| `tb/spa_front/test_spa_front.py` | `1e9a90984c3fe3b729a8547b13e2c493ce2309e7e9ce01a9a281f390b0e04976` | equal |
| `tb/spa_out/test_spa_out.py` | `26a9f3825b514903f159a101f415ae11985d92184f431eb54a60e3945805323d` | equal |
| `tb/spa_pfetch/test_spa_pfetch.py` | `c83841534e9add2af2a6fea57ebad863ac282e855e0f44743d5bcdc289867a83` | equal |
| `tb/spa_planes/test_spa_planes.py` | `5d7123ff24690d741fb46cfc30ee0522a7edafcdd51cd92314c0ad8998bb217d` | equal |
| `tb/spa_psplit/test_spa_psplit.py` | `60acc55deeeb43c87759bfde32a3c5ac4a3e111e35ab22c2faacd406707db9af` | equal |
| `tb/spa_qbuf/test_spa_qbuf.py` | `273f9cabc3fe2725a46c635ed0940852da3fb355137499c7e3666dcbbd3227ab` | equal |
| `tb/spa_rank/test_spa_rank.py` | `300bd56094dfe3efc4d1cd573bf4b4d53842925ddceb3130f72cb02b7b62c355` | equal |
| `tb/spa_rl/test_spa_rl.py` | `f4cffd63e5bd565d15cb835c431c7f3db99c827e7469dea260f5cfbfcff918d4` | equal |
| `tb/spa_route/test_spa_route.py` | `7dc4b68348c81d9e3846a16a2016a0243f443c570fd2dc2cfc804cdb739267c8` | equal |
| `tb/spa_sched/test_spa_sched.py` | `c16ee129331877b26725fdc72040163112b73235ddbd0be15f5fb2ac3ea21e5a` | equal |
| `tb/spa_scores/test_spa_scores.py` | `522604745e0ffebd032e9ca7eeefbe69bebed925acd0f2f77f5dacab46a42b2f` | equal |
| `tb/spa_select/test_spa_select.py` | `acdfe0ce8fa9d9ae2bed7d9f5aa0ebbaaf2c176641ba3150c83197af1a399318` | equal |
| `tb/spa_smax_ref/test_spa_smax_ref.py` | `284b714d6a4ba12e8591a9ae40622635315dbe724533c1f0cdc457e64564f9be` | equal |
| `tb/spa_smax/test_spa_smax.py` | `b203230f19929ef1003a9c0ab773095772cda89a299dedc055c73fc87a665bc7` | equal |
| `tb/spa_smax_wpipe/test_spa_smax_wpipe.py` | `b11d90867f2d8b10d0fdcb817e6dacec7c0ed92546b0f63299ce62d6f936813e` | equal |
| `tb/spa_smax_ybuf/test_spa_smax_ybuf.py` | `fdd33ce9343dcbbd10eb4057531fa554f0e748ec9373b02dc9fb6a5f7ba0fbe2` | equal |
| `tb/spa_vacc/test_spa_vacc.py` | `6e6186f8ddb1762ef0dace500d76861ddc18605291619daeeaf7bf14feb0d10c` | equal |
| `tb/spa_vmul/test_spa_vmul.py` | `3d52cbc872b3413a3db66dfc76a411078795a5de19136616fcc4b55059fc03c7` | equal |
| `tb/spa_vrf/test_spa_vrf.py` | `b927a5690af6bbdb9591dca662d98476122c3260674809afcef0fbe1af7a7e43` | equal |
| `tb/spa_vseq/test_spa_vseq.py` | `55029aba54d3243a49b3dd081f8aa3e1dd89d32d7c0b488e36fdc449fe6185f2` | equal |
| `walkthrough.md` | `1be196d21e178f95158827dc5b849b037a51df02ce6677b2623b2e1276f151fc` | merged (above) |
