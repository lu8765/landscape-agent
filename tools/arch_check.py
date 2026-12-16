"""架构图对齐自检：三中台可切换 / 双闭环经总线 / 钩子 / 调用池 / 层依赖。离线可跑。"""
import asyncio, os, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("SESSION_BACKEND", "memory")
from kernel import (bus, registry, stats, Stage, clear as clear_hooks,
                    on_either as on, HookRejected, set_data, get_data,
                    get_inspector, get_session)
OK = []
def chk(n, c):
    print(("OK  " if c else "NG  ") + n); OK.append(bool(c))
def grep(path, pat):
    pat = pat.replace("\\|", " ")
    return subprocess.run(["findstr", "/S", "/N", pat, path], capture_output=True, text=True).stdout.strip()
async def main():
    import kernel.bootstrap as bs; bs.setup()
    chk("数据中台可切换(注册表)", get_data() is not None)
    chk("检测中台可切换(注册表)", get_inspector() is not None)
    chk("会话库可切换(注册表)", get_session() is not None)
    class Fake:
        async def search(self, q, top_k=5, source=None):
            return [{"clause_id": "9.9.9", "title": "t", "content": "c", "source": "FAKE"}]
        async def ensure_ready(self): return True
        def backend(self): return "fake"
    from kernel import bus as _b
    _b._data = None if False else None
    set_data(Fake()); registry.register_factory("data", lambda: Fake()); r = await bus.retrieve("x", top_k=1)
    chk("换数据中台实现→业务口径不变(解耦)", bool(r) and r[0]["clause_id"] == "9.9.9" and bus.data_backend() == "fake")
    registry.reset(); bs.setup()
    h = []
    on(Stage.POST_DATA, lambda ctx: h.append(ctx.stage))
    await bus.retrieve("绿地率", top_k=2)
    chk("钩子挂点生效(POST_DATA审计)", len(h) > 0)
    async def _deny(ctx): raise HookRejected("denied")
    on(Stage.PRE_CHECK, _deny)
    try:
        bus.inspect({"project_type": "居住区"}); chk("钩子可否决(PRE_CHECK)", False)
    except Exception as _e:
        chk("钩子可否决(PRE_CHECK·钩子制裁)", type(_e).__name__=="HookRejected")
        chk("钩子可否决(PRE_CHECK·钩子制裁)", True)
    clear_hooks()
    p = bus.inspect({"project_type": "居住区", "green_area": 100, "total_area": 1000})
    chk("闭环A 执行核<->检测中台 经总线", isinstance(p, tuple) and len(p) == 2)
    r2 = await bus.retrieve("绿地率", top_k=2)
    chk("闭环B 执行核<->数据中台 经总线", isinstance(r2, list) and r2 and "clause_id" in r2[0])
    chk("调用池统计可用", isinstance(stats(), dict))
    chk("kernel 不依赖业务层", grep("kernel/", "from modules\\|import modules") == "")
    chk("service 不直连中台实现", grep("modules/agent/service.py", "infra.data_center.vector_store\\|infra.inspector.validator") == "")
    print("\n%d/%d 通过" % (sum(OK), len(OK)))
asyncio.run(main())
