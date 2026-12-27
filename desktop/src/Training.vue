<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref } from "vue"
import { Play, Square, RotateCcw, Check } from "lucide-vue-next"
import type { Variant } from "./model"

type Model = { key:string; kind:"policy"|"nnue"; id:string; validation:{max_error:number} }
type Job = {
  state:string; phase:string; kind:string; round?:number; rounds?:number; error?:string
  target?:number; games?:number; rows?:number; train_rows?:number; loss?:number; epoch?:number
  valid_rate?:number; truncated_rate?:number; policy_id?:string; device?:string; pairs_done?:number
  promoted?:boolean; arena?:{wins:number; draws:number; losses:number; truncated:number; ci:number[]}
}
type Status = {
  job?:Job; active?:Variant; busy:boolean; stopping:boolean; versions:Model[]; replay?:string
  previous?:object; selected:Record<string,string>
}
const props=defineProps<{variant:Variant; rpc:<T>(action:string,params:object)=>Promise<T>}>()
const variant=ref(props.variant)
const names={xiangqi:"中国象棋",chess:"国际象棋"}
const tasks={rounds:"训练闭环",generate:"自博弈",policy:"策略价值",nnue:"NNUE"}
const phases:Record<string,string>={queued:"排队中",init:"初始化",generate:"自博弈",train:"正在训练",annotate:"标注棋谱",export:"导出校验",arena:"配对评测",complete:"已完成",done:"已完成",failed:"失败",cancelled:"已停止"}
const kind=ref<keyof typeof tasks>("rounds")
const info=ref<Status>()
const job=computed(()=>info.value?.job)
const fields=ref({rounds:2,games:4,active:2,threads:4,simulations:64,plies:160,epochs:1,batch:32,pairs:1,eval_ms:50,eval_plies:160})
const bootstrap=ref(false),follow=ref(false),amp=ref(false),records=ref(true)
const device=ref("auto"),candidate=ref(""),error=ref(""),pending=ref(false)
const generating=computed(()=>["generate","rounds"].includes(kind.value))
const evaluating=computed(()=>["rounds","policy"].includes(kind.value))
const percent=(n?:number)=>n==null?"—":(n*100).toFixed(1)+"%"
let timer:number|undefined,seq=0
async function request(action="status",args:object={}){
  if(pending.value)return
  const requestId=++seq
  if(action!=="status"){ pending.value=true;error.value="" }
  try{
    const data=await props.rpc<Status>("training."+action,{variant:variant.value,...args})
    if(seq===requestId) info.value=data
  }catch(e){error.value=String(e)}
  finally{ if(seq===requestId) pending.value=false }
}
function change(){
  candidate.value=""
  info.value=undefined
  error.value=""
  request()
}
function start(){
  request("start",{kind:kind.value,records:records.value,options:{...fields.value,device:device.value,
    candidate:kind.value==="nnue"?null:candidate.value||null,bootstrap:bootstrap.value,
    follow_candidate:kind.value==="rounds"&&follow.value,amp:amp.value}})
}
onMounted(()=>{request();timer=window.setInterval(()=>request(),600)})
onUnmounted(()=>window.clearInterval(timer))
</script>

<template>
  <div class="lab">
    <div class="row">
      <select id="train-variant" v-model="variant" :disabled="pending" @change="change">
        <option v-for="(label,v) in names" :key="v" :value="v">{{ label }}</option>
      </select>
      <div class="tabs">
        <button v-for="(label,k) in tasks" :id="'task-'+k" :key="k" :class="{picked:kind===k}" @click="kind=k">{{label}}</button>
      </div>
    </div>
    <fieldset :disabled="pending||info?.busy">
      <div class="fields">
        <template v-if="generating">
          <label v-if="kind==='rounds'">总轮数<input id="train-rounds" v-model.number="fields.rounds" type="number" min="1"/></label>
          <label>每轮局数<input id="train-games" v-model.number="fields.games" type="number" min="1"/></label>
          <label>并发局数<input id="train-active" v-model.number="fields.active" type="number" min="1"/></label>
          <label>总线程<input v-model.number="fields.threads" type="number" min="1" max="32"/></label>
          <label>每步模拟<input id="train-sims" v-model.number="fields.simulations" type="number" min="1"/></label>
          <label>半回合上限<input id="train-plies" v-model.number="fields.plies" type="number" min="1"/></label>
        </template>
        <template v-if="kind!=='generate'">
          <label>训练设备<select id="train-device" v-model="device"><option value="auto">自动</option><option value="cpu">CPU</option><option value="cuda">CUDA</option></select></label>
          <label>训练遍数<input v-model.number="fields.epochs" type="number" min="1"/></label>
          <label>批大小<input v-model.number="fields.batch" type="number" min="1"/></label>
        </template>
        <template v-if="evaluating">
          <label>评测对数<input v-model.number="fields.pairs" type="number" min="1" max="400"/></label>
          <label>每步毫秒<input v-model.number="fields.eval_ms" type="number" min="10"/></label>
          <label>评测步限<input id="eval-plies" v-model.number="fields.eval_plies" type="number" min="1"/></label>
        </template>
      </div>
      <label v-if="kind==='nnue'">训练数据<select id="train-source" v-model="records"><option :value="true">本地棋谱库</option><option :value="false">内置示例 · 仅验证流程</option></select></label>
      <template v-else>
        <label>初始策略<select v-model="candidate">
          <option value="">当前版本{{info?.selected.policy?"":"（暂无策略权重）"}}</option>
          <option v-for="m in info?.versions.filter(m=>m.kind==='policy')" :key="m.key" :value="m.key">{{m.id}} · {{m.key.slice(-5)}}</option>
        </select></label>
        <div class="flags">
          <label v-if="generating"><input id="train-bootstrap" type="checkbox" v-model="bootstrap"/>无权重时允许冷启动</label>
          <label v-if="kind==='rounds'"><input id="train-follow" type="checkbox" v-model="follow"/>下轮沿用实验候选</label>
          <label v-if="evaluating&&device!=='cpu'"><input type="checkbox" v-model="amp"/>CUDA 混合精度</label>
        </div>
        <small v-if="kind==='policy'">{{ info?.replay ? "最近自博弈批次 "+info.replay : "暂无数据，请先完成自博弈" }}</small>
      </template>
    </fieldset>
    <div class="row">
      <small>{{ evaluating?"导出后自动校验，少于 100 对不自动晋级":kind==="nnue"?"训练后自动导出并校验增量推理":"仅使用 B 融合，保留真实访问分布" }}</small>
      <div class="controls">
        <button id="train-stop" v-if="info?.busy" :disabled="pending||info.stopping" @click="request('stop')"><Square/>{{info.stopping?"停止中":"停止"+names[info.active!]}}</button>
        <template v-else>
          <button v-if="job&&['cancelled','failed'].includes(job.state)" id="train-resume" :disabled="pending" @click="request('resume')"><RotateCcw/>恢复任务</button>
          <button id="train-start" class="picked" :disabled="pending||!info||(kind==='policy'&&!info.replay)" @click="start"><Play/>开始{{ tasks[kind] }}</button>
        </template>
      </div>
    </div>
    <div v-if="job" id="train-job" :data-state="job.state" class="summary">
      <div class="row"><b>{{tasks[job.kind as keyof typeof tasks]}} · {{phases[job.state==="running"?job.phase:job.state]}}</b>
        <span v-if="job.round">第 {{job.round}} / {{job.rounds}} 轮　{{job.device?.toUpperCase()}} {{job.epoch? " · 第 "+job.epoch+" 遍":""}}</span>
      </div>
      <div class="metrics">
        <span>完成局数<b>{{job.games??"—"}}{{job.target?"/"+job.target:""}}</b></span>
        <span>样本数<b>{{job.rows??job.train_rows??"—"}}</b></span>
        <span>价值有效率<b>{{percent(job.valid_rate)}}</b></span>
        <span>截断率<b>{{percent(job.truncated_rate)}}</b></span>
        <span>损失<b>{{job.loss?.toFixed(4)??"—"}}</b></span>
      </div>
      <small v-if="job.policy_id">生成模型 {{job.policy_id}}</small>
      <p v-if="job.arena">评测 {{job.arena.wins}} 胜 {{job.arena.draws}} 和 {{job.arena.losses}} 负 · {{job.arena.truncated}} 截断　95% 区间 {{job.arena.ci.map(percent).join(" – ")}} · {{job.promoted?"已晋级":"未晋级"}}</p>
      <p v-else-if="job.phase==='arena'">已完成 {{job.pairs_done}} 对</p>
    </div>
    <p class="error" v-if="error||job?.error">{{error||job?.error}}</p>
    <div class="row"><b>模型版本 <small>仅影响新对局</small></b>
      <button id="train-rollback" :disabled="!info?.previous||pending" @click="request('rollback')"><RotateCcw/>回滚</button>
    </div>
    <small v-if="!info?.versions.length">完成训练后，可在这里选择已校验的模型。</small>
    <div v-for="m in info?.versions" :key="m.key" class="row version">
      <div>{{m.kind==="nnue"?"NNUE":"策略价值"}} · {{m.id}}<small>{{m.key.slice(0,8)}} / 第 {{m.key.split("-")[1]}} 轮 · 校验误差 {{m.validation.max_error.toExponential(2)}}</small></div>
      <span v-if="info?.selected[m.kind]===m.key"><Check/>已选用</span>
      <button v-else :disabled="pending" class="use-model" @click="request('select',{key:m.key})">选用</button>
    </div>
  </div>
</template>

<style scoped>
.lab,fieldset{display:grid;gap:15px;min-width:0}
fieldset{border:0;padding:0;margin:0}
.lab .row{justify-content:space-between;gap:12px}
.lab #train-variant{width:138px}
.tabs,.controls,.flags,.flags label,.version span{display:flex;align-items:center;gap:6px}
.flags{gap:18px;flex-wrap:wrap}
.lab .flags input{width:16px;height:16px;accent-color:var(--green)}
.picked,.picked:hover{background:var(--green);color:#fff}
.fields,.metrics{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:10px}
.lab label,.lab small,.metrics span{font-size:13px;color:var(--muted)}
.fields input,.fields select{min-width:0;padding:7px}
.summary{border-radius:12px;padding:16px;background:#edf4ee;display:grid;gap:12px}
.metrics{grid-template-columns:repeat(5,1fr)}
.metrics b{display:block;margin-top:4px;font-size:18px;color:#164635;font-variant-numeric:tabular-nums}
.version{border-top:1px solid var(--border);padding-top:10px}
.version small{display:block;margin-top:4px}
.version span{color:var(--green)}
.error{color:#ab382e;overflow-wrap:anywhere}
</style>
