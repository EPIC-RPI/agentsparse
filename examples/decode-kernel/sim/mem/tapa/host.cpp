// TAPA host of the memory tasks' test graphs (tapa/dk_mem_tests.cpp): one golden case
// directory (model/gen_vectors.py) in, its graph run (software simulation, or with
// --bitstream the XO's co-simulation), every output stream and the image after the call
// compared word for word with the golden. Prints "CASE <name> PASS|FAIL".
#include <cstdio>
#include <fstream>
#include <array>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include <atomic>
#include <chrono>
#include <thread>
#include <unistd.h>

#include <ap_int.h>
#include <gflags/gflags.h>
#include <tapa.h>

typedef ap_uint<512> bus_t;
typedef ap_uint<256> beat_t;
typedef ap_uint<32> tokw_t;

void WrdTop(tapa::mmap<bus_t>, uint32_t, tapa::mmap<beat_t>, tapa::mmap<bus_t>, uint32_t);
void KvmemTop(tapa::mmap<bus_t>, uint32_t, tapa::mmap<bus_t>, uint32_t,
              tapa::mmap<bus_t>, uint32_t, tapa::mmap<beat_t>, uint64_t,
              tapa::mmap<bus_t>, uint32_t, tapa::mmap<bus_t>, uint32_t, tapa::mmap<bus_t>,
              uint32_t);
void KvTop(tapa::mmap<bus_t>, uint32_t, tapa::mmap<bus_t>, uint32_t,
           tapa::mmap<bus_t>, uint32_t, tapa::mmap<beat_t>, uint64_t, uint64_t,
           tapa::mmap<bus_t>, uint32_t, tapa::mmap<bus_t>, uint32_t, tapa::mmap<bus_t>,
           uint32_t, tapa::mmap<bus_t>, uint32_t);
void GrdTop(tapa::mmap<bus_t>, uint32_t, tapa::mmap<beat_t>, tapa::mmap<bus_t>, uint32_t,
            tapa::mmap<bus_t>, tapa::mmap<ap_uint<32>>, uint32_t);
void RrdTop(tapa::mmap<bus_t>, uint32_t, tapa::mmap<beat_t>, tapa::mmap<bus_t>, uint32_t,
            tapa::mmap<bus_t>, tapa::mmap<ap_uint<32>>, uint32_t);
void ErdTop(tapa::mmap<bus_t>, uint32_t, tapa::mmap<beat_t>, tapa::mmap<tokw_t>,
            tapa::mmap<bus_t>, uint32_t, tapa::mmap<bus_t>, uint32_t, tapa::mmap<bus_t>,
            uint32_t);

#ifndef DK_SHAPE_RUN  // the rmux test graph is two ports (toy-D); a shape run leaves it out
void RmuxTop(tapa::mmap<bus_t>, uint32_t, tapa::mmaps<beat_t, 2>, uint32_t, uint64_t, uint32_t,
             tapa::mmap<bus_t>, uint32_t, tapa::mmap<bus_t>, uint32_t, tapa::mmaps<bus_t, 2>,
             uint32_t);
#endif

void PwrTop(tapa::mmap<bus_t>, uint32_t, tapa::mmap<bus_t>, tapa::mmap<ap_uint<32>>, uint32_t,
            tapa::mmap<bus_t>, uint32_t, tapa::mmap<bus_t>, uint32_t, tapa::mmap<bus_t>,
            uint32_t, tapa::mmap<bus_t>, uint32_t, tapa::mmap<beat_t>, uint32_t,
            tapa::mmap<bus_t>, uint32_t);

void TrdTop(tapa::mmap<bus_t>, uint32_t, tapa::mmap<beat_t>, tapa::mmap<bus_t>, uint32_t,
            tapa::mmap<bus_t>, uint32_t);

#define SB_Q tapa::mmap<bus_t>, uint32_t
void SbRdTop(SB_Q, SB_Q, SB_Q, tapa::mmap<beat_t>, SB_Q, SB_Q, SB_Q);
void SbRwTop(SB_Q, SB_Q, SB_Q, tapa::mmap<beat_t>, SB_Q, SB_Q, SB_Q);
void SbaTop(SB_Q, SB_Q, SB_Q, tapa::mmap<beat_t>, SB_Q, SB_Q, SB_Q, SB_Q, tapa::mmap<bus_t>,
            tapa::mmap<ap_uint<32>>, uint32_t, SB_Q, SB_Q);
void SbbTop(SB_Q, SB_Q, tapa::mmap<bus_t>, tapa::mmap<ap_uint<32>>, uint32_t, SB_Q, SB_Q, SB_Q,
            SB_Q, SB_Q, tapa::mmap<beat_t>, uint32_t, SB_Q, tapa::mmap<bus_t>,
            tapa::mmap<ap_uint<32>>, uint32_t, SB_Q, SB_Q);
void SbaGateTop(SB_Q, SB_Q, tapa::mmap<beat_t>, SB_Q, SB_Q, tapa::mmap<bus_t>,
                tapa::mmap<ap_uint<32>>, uint32_t, SB_Q, SB_Q);
void SbaGateShallowTop(SB_Q, SB_Q, tapa::mmap<beat_t>, SB_Q, SB_Q, tapa::mmap<bus_t>,
                       tapa::mmap<ap_uint<32>>, uint32_t, SB_Q, SB_Q);
void SbbRaceTop(SB_Q, SB_Q, SB_Q, tapa::mmap<beat_t>, uint32_t, SB_Q, tapa::mmap<bus_t>,
                tapa::mmap<ap_uint<32>>, uint32_t, SB_Q, SB_Q);
DEFINE_bool(shallow, false, "the gate graph with response streams of depth 2");
DEFINE_string(bitstream, "", "path to the XO; software simulation if empty");
DEFINE_string(case_dir, "", "a golden case directory");
DEFINE_int32(watchdog, 120,
             "software simulation: seconds before a run that has not finished is stopped and "
             "diagnosed (each output stream's words so far against the golden); 0: none");

static const char *WIDTHS[][2] = {
    {"cmd", "128"}, {"done", "128"}, {"mreq", "72"}, {"mrsp", "259"}, {"aw", "64"},
    {"w", "289"},   {"b", "8"},      {"mdone", "128"}, {"tok", "257"}, {"ack", "32"},
    {"wb", "257"},  {"out", "513"},  {"row", "257"},  {"tokin", "32"}, {"areq", "72"},
    {"arsp", "259"}, {"rdone", "128"}, {"mdone0", "128"}, {"mdone1", "128"},
    {"pr_h", "513"}, {"pr_tap", "257"}, {"pr_q", "257"}, {"pr_tok", "256"},
    {"pr_tokin", "32"}, {"tab", "257"}, {"req0", "257"}, {"req1", "257"}, {"req2", "257"},
    {"rsp0", "257"}, {"rsp1", "257"}, {"rsp2", "257"}, {"cmd_e", "128"}, {"cmd_g", "128"},
    {"cmd_t", "128"}, {"cmd_r", "128"}, {"cmd_p", "128"}, {"e_done", "128"},
    {"g_done", "128"}, {"t_done", "128"}, {"r_done", "128"}, {"p_done", "128"},
    {"gain", "513"}, {"rope", "513"}};

static int width(const std::string &s) {
  for (auto &w : WIDTHS)
    if (s == w[0]) return atoi(w[1]);
  fprintf(stderr, "no width for %s\n", s.c_str());
  exit(2);
}

static std::string slurp(const std::string &p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) {
    fprintf(stderr, "cannot read %s\n", p.c_str());
    exit(2);
  }
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

static long long meta(const std::string &key) {
  const std::string j = slurp(FLAGS_case_dir + "/meta.json");
  const std::string pat = "\"" + key + "\": ";
  const size_t p = j.find(pat);
  if (p == std::string::npos) return -1;
  return atoll(j.c_str() + p + pat.size());
}

// a stream's words (meta n_<s>) as 1024-bit values
static std::vector<ap_uint<1024>> words(const std::string &s) {
  const std::string raw = slurp(FLAGS_case_dir + "/" + s + ".bin");
  const int nb = (width(s) + 7) / 8;
  std::vector<ap_uint<1024>> v(raw.size() / nb);
  for (size_t i = 0; i < v.size(); i++) {
    ap_uint<1024> x = 0;
    for (int b = nb - 1; b >= 0; b--) x = (x << 8) | (unsigned char)raw[i * nb + b];
    v[i] = x;
  }
  return v;
}

static std::vector<bus_t> bus(const std::string &s) {
  std::vector<bus_t> v;
  for (auto &x : words(s)) v.push_back(x(511, 0));
  if (v.empty()) v.push_back(0);  // a buffer is never empty
  return v;
}

template <class W>
static std::vector<W> image(const std::string &name, size_t extra = 0) {
  const std::string raw = slurp(FLAGS_case_dir + "/" + name + ".bin");
  const int nb = W::width / 8;
  std::vector<W> v(raw.size() / nb + extra, 0);
  for (size_t i = 0; i < raw.size() / nb; i++) {
    W x = 0;
    for (int b = nb - 1; b >= 0; b--) x = (x << 8) | (unsigned char)raw[i * nb + b];
    v[i] = x;
  }
  return v;
}

static int bad = 0;

static void check(const std::string &s, std::vector<bus_t> got,
                  const std::vector<ap_uint<32>> *lst = nullptr, int mask_value_of = -1) {
  const auto want = words(s);
  if (mask_value_of >= 0) {  // a counter whose value is a cycle count: not predicted
    printf("  %s[%d]: value %s (not checked)\n", s.c_str(), mask_value_of,
           got[mask_value_of](63, 0).to_string(10).c_str());
    got[mask_value_of](63, 0) = 0;
  }
  int n_bad = 0;
  for (size_t i = 0; i < want.size(); i++) {
    ap_uint<1024> g = 0;
    g(511, 0) = got[i];
    if (lst) g[512] = (*lst)[i][0];
    if (g != want[i]) {
      if (n_bad < 3)
        printf("  %s[%zu]: got %s want %s\n", s.c_str(), i, g.to_string(16).c_str(),
               want[i].to_string(16).c_str());
      n_bad++;
    }
  }
  printf("  %s: %zu words, %d differ\n", s.c_str(), want.size(), n_bad);
  bad += n_bad;
}

static void check_image(const std::vector<beat_t> &mem) {
  const auto want = image<beat_t>("mem_after");
  int n_bad = 0;
  for (size_t i = 0; i < want.size(); i++)
    if (mem[i] != want[i] && n_bad++ < 3) printf("  mem beat %zu differs\n", i);
  printf("  image: %zu beats, %d differ\n", want.size(), n_bad);
  bad += n_bad;
}

// every output buffer, by stream name, for the watchdog's diagnosis (a vector's heap
// buffer survives the move out of outbuf)
static std::vector<std::pair<std::string, std::pair<const bus_t *, size_t>>> g_outs;
static std::atomic<bool> g_finished{false};

static std::vector<bus_t> outbuf(const std::string &s) {
  std::vector<bus_t> v(std::max<long long>(1, meta("n_" + s)), 0);
  g_outs.push_back({s, {v.data(), v.size()}});
  return v;
}

// A run that does not finish (a task blocked on a channel that never gets its words, as a
// response routed to the wrong client leaves it): name each output stream with its words
// so far as the golden's, and fail. The streams short of their count are the stuck ones.
static void watchdog(int seconds) {
  for (int t = 0; t < 10 * seconds; t++) {
    if (g_finished) return;
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
  const std::string name = FLAGS_case_dir.substr(FLAGS_case_dir.find_last_of('/') + 1);
  printf("WATCHDOG: %s not finished after %d s; outputs so far against the golden:\n",
         name.c_str(), seconds);
  for (auto &o : g_outs) {
    const auto want = words(o.first);
    size_t k = 0;
    while (k < want.size() && k < o.second.second && o.second.first[k] == want[k](511, 0)) k++;
    printf("  %s: %zu of %zu words as the golden%s\n", o.first.c_str(), k, want.size(),
           k < want.size() ? "  <- stuck or wrong here" : "");
  }
  printf("CASE %s FAIL (watchdog: did not finish; the streams marked above)\n", name.c_str());
  fflush(stdout);
  _exit(3);
}

int main(int argc, char *argv[]) {
  gflags::ParseCommandLineFlags(&argc, &argv, true);
  const int task = (int)meta("task");
  const auto n = [](const char *s) { return (uint32_t)meta(std::string("n_") + s); };
  int64_t ns = 0;
  const std::string &bit = FLAGS_bitstream;
  std::thread wd;
  if (bit.empty() && FLAGS_watchdog > 0) wd = std::thread(watchdog, FLAGS_watchdog);
  if (task == 0) {  // w_rd
    auto cmd = bus("cmd");
    auto mem = image<beat_t>("mem");
    auto wb = outbuf("wb");
    ns = tapa::invoke(WrdTop, bit, tapa::read_only_mmap<bus_t>(cmd), n("cmd"),
                      tapa::read_only_mmap<beat_t>(mem), tapa::write_only_mmap<bus_t>(wb),
                      n("wb"));
    check("wb", wb);
  } else if (task == 1) {  // kv_mem
    auto req = bus("mreq"), aw = bus("aw"), w = bus("w");
    auto mem = image<beat_t>("mem");
    auto rsp = outbuf("mrsp"), b = outbuf("b"), md = outbuf("mdone");
    ns = tapa::invoke(KvmemTop, bit, tapa::read_only_mmap<bus_t>(req), n("mreq"),
                      tapa::read_only_mmap<bus_t>(aw), n("aw"),
                      tapa::read_only_mmap<bus_t>(w), n("w"),
                      tapa::read_write_mmap<beat_t>(mem), (uint64_t)meta("kv_bytes"),
                      tapa::write_only_mmap<bus_t>(rsp), n("mrsp"),
                      tapa::write_only_mmap<bus_t>(b), n("b"),
                      tapa::write_only_mmap<bus_t>(md), n("mdone"));
    check("mrsp", rsp);
    check("b", b);
    check("mdone", md);
    check_image(mem);
  } else if (task == 6) {  // kv_app + kv_mem
    auto cmd = bus("cmd"), tok = bus("tok"), req = bus("mreq");
    auto mem = image<beat_t>("mem");
    auto done = outbuf("done"), ack = outbuf("ack"), rsp = outbuf("mrsp"), md = outbuf("mdone");
    ns = tapa::invoke(KvTop, bit, tapa::read_only_mmap<bus_t>(cmd), n("cmd"),
                      tapa::read_only_mmap<bus_t>(tok), n("tok"),
                      tapa::read_only_mmap<bus_t>(req), n("mreq"),
                      tapa::read_write_mmap<beat_t>(mem), (uint64_t)meta("kv_bytes"),
                      (uint64_t)meta("kv_bytes"), tapa::write_only_mmap<bus_t>(done), n("done"),
                      tapa::write_only_mmap<bus_t>(ack), n("ack"),
                      tapa::write_only_mmap<bus_t>(rsp), n("mrsp"),
                      tapa::write_only_mmap<bus_t>(md), n("mdone"));
    check("done", done);
    check("ack", ack);
    check("mrsp", rsp);
    check("mdone", md);
    check_image(mem);
  } else if (task == 3 || task == 4) {  // g_rd, r_rd
    auto cmd = bus("cmd");
    auto mem = image<beat_t>("mem");
    auto done = outbuf("done"), out = outbuf("out");
    std::vector<ap_uint<32>> lst(out.size(), 0);
    ns = tapa::invoke(task == 3 ? GrdTop : RrdTop, bit,
                      tapa::read_only_mmap<bus_t>(cmd), n("cmd"),
                      tapa::read_only_mmap<beat_t>(mem), tapa::write_only_mmap<bus_t>(done),
                      n("done"), tapa::write_only_mmap<bus_t>(out),
                      tapa::write_only_mmap<ap_uint<32>>(lst), n("out"));
    check("done", done);
    check("out", out, &lst);
  } else if (task == 5) {  // e_rd
    auto cmd = bus("cmd");
    auto emb = image<beat_t>("mem");
    auto tok = image<tokw_t>("tok");
    auto done = outbuf("done"), row = outbuf("row"), tin = outbuf("tokin");
    ns = tapa::invoke(ErdTop, bit, tapa::read_only_mmap<bus_t>(cmd), n("cmd"),
                      tapa::read_only_mmap<beat_t>(emb), tapa::read_only_mmap<tokw_t>(tok),
                      tapa::write_only_mmap<bus_t>(done), n("done"),
                      tapa::write_only_mmap<bus_t>(row), n("row"),
                      tapa::write_only_mmap<bus_t>(tin), n("tokin"));
    check("done", done);
    check("row", row);
    check("tokin", tin);
  } else if (task == 9) {  // t_rd
    auto cmd = bus("cmd");
    auto mem = image<beat_t>("mem");
    auto done = outbuf("done"), tab = outbuf("tab");
    ns = tapa::invoke(TrdTop, bit, tapa::read_only_mmap<bus_t>(cmd), n("cmd"),
                      tapa::read_only_mmap<beat_t>(mem), tapa::write_only_mmap<bus_t>(done),
                      n("done"), tapa::write_only_mmap<bus_t>(tab), n("tab"));
    check("done", done);
    check("tab", tab);
  } else if (task == 8) {  // p_wr
    auto cmd = bus("cmd"), tap = bus("pr_tap"), q = bus("pr_q"), tok = bus("pr_tok"),
         tin = bus("pr_tokin");
    std::vector<bus_t> h;
    std::vector<ap_uint<32>> hl;
    for (auto &x : words("pr_h")) {
      h.push_back(x(511, 0));
      hl.push_back(x[512]);
    }
    if (h.empty()) { h.push_back(0); hl.push_back(0); }
    auto mem = image<beat_t>("mem");
    auto done = outbuf("done");
    ns = tapa::invoke(PwrTop, bit, tapa::read_only_mmap<bus_t>(cmd), n("cmd"),
                      tapa::read_only_mmap<bus_t>(h), tapa::read_only_mmap<ap_uint<32>>(hl),
                      n("pr_h"), tapa::read_only_mmap<bus_t>(tap), n("pr_tap"),
                      tapa::read_only_mmap<bus_t>(q), n("pr_q"),
                      tapa::read_only_mmap<bus_t>(tok), n("pr_tok"),
                      tapa::read_only_mmap<bus_t>(tin), n("pr_tokin"),
                      tapa::read_write_mmap<beat_t>(mem), (uint32_t)meta("probe"),
                      tapa::write_only_mmap<bus_t>(done), n("done"));
    check("done", done);
    check_image(mem);
  } else if (task == 10 || task == 11) {  // sb_rd, sb_rw alone
    auto q0 = bus("req0"), q1 = bus("req1"), q2 = bus("req2");
    auto mem = image<beat_t>("mem");
    auto r0 = outbuf("rsp0"), r1 = outbuf("rsp1"), r2 = outbuf("rsp2");
    ns = tapa::invoke(task == 10 ? SbRdTop : SbRwTop, bit, tapa::read_only_mmap<bus_t>(q0),
                      n("req0"), tapa::read_only_mmap<bus_t>(q1), n("req1"),
                      tapa::read_only_mmap<bus_t>(q2), n("req2"),
                      tapa::read_write_mmap<beat_t>(mem), tapa::write_only_mmap<bus_t>(r0),
                      n("rsp0"), tapa::write_only_mmap<bus_t>(r1), n("rsp1"),
                      tapa::write_only_mmap<bus_t>(r2), n("rsp2"));
    check("rsp0", r0);
    check("rsp1", r1);
    check("rsp2", r2);
    if (task == 11) check_image(mem);
  } else if (task == 12) {  // sba: e_rd_sb, g_rd_sb, t_rd_sb, sb_rd
    auto ce = bus("cmd_e"), cg = bus("cmd_g"), ct = bus("cmd_t");
    auto mem = image<beat_t>("mem");
    auto ed = outbuf("e_done"), row = outbuf("row"), tin = outbuf("tokin"),
         gd = outbuf("g_done"), gain = outbuf("gain"), td = outbuf("t_done"),
         tab = outbuf("tab");
    std::vector<ap_uint<32>> gl(gain.size(), 0);
    ns = tapa::invoke(SbaTop, bit, tapa::read_only_mmap<bus_t>(ce), n("cmd_e"),
                      tapa::read_only_mmap<bus_t>(cg), n("cmd_g"),
                      tapa::read_only_mmap<bus_t>(ct), n("cmd_t"),
                      tapa::read_only_mmap<beat_t>(mem), tapa::write_only_mmap<bus_t>(ed),
                      n("e_done"), tapa::write_only_mmap<bus_t>(row), n("row"),
                      tapa::write_only_mmap<bus_t>(tin), n("tokin"),
                      tapa::write_only_mmap<bus_t>(gd), n("g_done"),
                      tapa::write_only_mmap<bus_t>(gain), tapa::write_only_mmap<ap_uint<32>>(gl),
                      n("gain"), tapa::write_only_mmap<bus_t>(td), n("t_done"),
                      tapa::write_only_mmap<bus_t>(tab), n("tab"));
    check("e_done", ed);
    check("row", row);
    check("tokin", tin);
    check("g_done", gd);
    check("gain", gain, &gl);
    check("t_done", td);
    check("tab", tab);
  } else if (task == 14) {  // the order rule's deadlock: SbaGateTop (or shallow)
    auto ce = bus("cmd_e"), ct = bus("cmd_t");
    auto mem = image<beat_t>("mem");
    auto ed = outbuf("e_done"), gd = outbuf("g_done"), gain = outbuf("gain"),
         td = outbuf("t_done"), tab = outbuf("tab");
    std::vector<ap_uint<32>> gl(gain.size(), 0);
    ns = tapa::invoke(FLAGS_shallow ? SbaGateShallowTop : SbaGateTop, bit,
                      tapa::read_only_mmap<bus_t>(ce), n("cmd_e"),
                      tapa::read_only_mmap<bus_t>(ct), n("cmd_t"),
                      tapa::read_only_mmap<beat_t>(mem), tapa::write_only_mmap<bus_t>(ed),
                      n("e_done"), tapa::write_only_mmap<bus_t>(gd), n("g_done"),
                      tapa::write_only_mmap<bus_t>(gain), tapa::write_only_mmap<ap_uint<32>>(gl),
                      n("gain"), tapa::write_only_mmap<bus_t>(td), n("t_done"),
                      tapa::write_only_mmap<bus_t>(tab), n("tab"));
    check("e_done", ed);
    check("g_done", gd);
    check("gain", gain, &gl);
    check("t_done", td);
    check("tab", tab);
  } else if (task == 15) {  // the write race: SbbRaceTop
    auto cp = bus("cmd_p"), tap = bus("pr_tap"), q2 = bus("req2");
    auto mem = image<beat_t>("mem");
    auto rd = outbuf("r_done"), rope = outbuf("rope"), pd = outbuf("p_done"),
         r2 = outbuf("rsp2");
    std::vector<ap_uint<32>> rl(rope.size(), 0);
    ns = tapa::invoke(SbbRaceTop, bit, tapa::read_only_mmap<bus_t>(cp), n("cmd_p"),
                      tapa::read_only_mmap<bus_t>(tap), n("pr_tap"),
                      tapa::read_only_mmap<bus_t>(q2), n("req2"),
                      tapa::read_write_mmap<beat_t>(mem), (uint32_t)meta("probe"),
                      tapa::write_only_mmap<bus_t>(rd), n("r_done"),
                      tapa::write_only_mmap<bus_t>(rope), tapa::write_only_mmap<ap_uint<32>>(rl),
                      n("rope"), tapa::write_only_mmap<bus_t>(pd), n("p_done"),
                      tapa::write_only_mmap<bus_t>(r2), n("rsp2"));
    check("r_done", rd);
    check("rope", rope, &rl);
    check("p_done", pd);
    check("rsp2", r2);
    check_image(mem);
  } else if (task == 13) {  // sbb: r_rd_sb, p_wr_sb, the stat stand-in, sb_rw
    auto cr = bus("cmd_r"), cp = bus("cmd_p"), tap = bus("pr_tap"), q = bus("pr_q"),
         tok = bus("pr_tok"), tn = bus("pr_tokin"), q2 = bus("req2");
    std::vector<bus_t> h;
    std::vector<ap_uint<32>> hl;
    for (auto &x : words("pr_h")) {
      h.push_back(x(511, 0));
      hl.push_back(x[512]);
    }
    if (h.empty()) { h.push_back(0); hl.push_back(0); }
    auto mem = image<beat_t>("mem");
    auto rd = outbuf("r_done"), rope = outbuf("rope"), pd = outbuf("p_done"),
         r2 = outbuf("rsp2");
    std::vector<ap_uint<32>> rl(rope.size(), 0);
    ns = tapa::invoke(SbbTop, bit, tapa::read_only_mmap<bus_t>(cr), n("cmd_r"),
                      tapa::read_only_mmap<bus_t>(cp), n("cmd_p"),
                      tapa::read_only_mmap<bus_t>(h), tapa::read_only_mmap<ap_uint<32>>(hl),
                      n("pr_h"), tapa::read_only_mmap<bus_t>(tap), n("pr_tap"),
                      tapa::read_only_mmap<bus_t>(q), n("pr_q"),
                      tapa::read_only_mmap<bus_t>(tok), n("pr_tok"),
                      tapa::read_only_mmap<bus_t>(tn), n("pr_tokin"),
                      tapa::read_only_mmap<bus_t>(q2), n("req2"),
                      tapa::read_write_mmap<beat_t>(mem), (uint32_t)meta("probe"),
                      tapa::write_only_mmap<bus_t>(rd), n("r_done"),
                      tapa::write_only_mmap<bus_t>(rope), tapa::write_only_mmap<ap_uint<32>>(rl),
                      n("rope"), tapa::write_only_mmap<bus_t>(pd), n("p_done"),
                      tapa::write_only_mmap<bus_t>(r2), n("rsp2"));
    check("r_done", rd);
    check("rope", rope, &rl);
    check("p_done", pd);
    check("rsp2", r2);
    check_image(mem);
#ifndef DK_SHAPE_RUN
  } else if (task == 7) {  // attn_rmux + kv_mem x 2
    auto req = bus("areq");
    std::array<std::vector<beat_t>, 2> mems = {image<beat_t>("mem0"), image<beat_t>("mem1")};
    auto rsp = outbuf("arsp"), rd = outbuf("rdone");
    std::array<std::vector<bus_t>, 2> md = {outbuf("mdone0"), outbuf("mdone1")};
    ns = tapa::invoke(RmuxTop, bit, tapa::read_only_mmap<bus_t>(req), n("areq"),
                      tapa::read_only_mmaps<beat_t, 2>(mems), (uint32_t)meta("kv_bytes"),
                      (uint64_t)meta("kv_bytes"), (uint32_t)meta("eng"), tapa::write_only_mmap<bus_t>(rsp), n("arsp"),
                      tapa::write_only_mmap<bus_t>(rd), n("rdone"),
                      tapa::write_only_mmaps<bus_t, 2>(md), n("mdone0"));
    check("arsp", rsp);
    check("rdone", rd, nullptr, (int)meta("mask_rdone"));
    check("mdone0", md[0]);
    check("mdone1", md[1]);
#endif
  } else {
    printf("task %d has no TAPA graph here (kv_app alone: the back-pressure check)\n", task);
    g_finished = true;
    if (wd.joinable()) wd.join();
    return 2;
  }
  g_finished = true;
  if (wd.joinable()) wd.join();
  const std::string name = FLAGS_case_dir.substr(FLAGS_case_dir.find_last_of('/') + 1);
  printf("CASE %s %s (kernel time %lld ns)\n", name.c_str(), bad ? "FAIL" : "PASS",
         (long long)ns);
  return bad != 0;
}
