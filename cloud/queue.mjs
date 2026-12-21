// Fixed-point estimates in ten-thousandths of the creator's billing currency.
function units(value){
  const match=/^(\d{1,7})(?:\.(\d{1,4}))?$/.exec(String(value).trim());
  if(!match)throw Error("请输入有效的每秒单价和总预算，最多四位小数");
  const amount=Number(match[1])*10000+Number((match[2]||"").padEnd(4,"0"));
  if(amount<1)throw Error("单价和预算必须大于零");
  return amount;
}
export function quote(config,count){
  const {duration,retakes}=config;
  if(!Number.isInteger(count)||count<1||count>32||!Number.isInteger(duration)||duration<4||duration>15||
      ![0,1,2].includes(retakes))throw Error("镜数、时长或重拍次数无效");
  const cost=units(config.price)*duration,cap=units(config.budget);
  const limit=Math.min(count*(1+retakes),Math.floor(cap/cost));
  if(limit<count)throw Error("预算不足，首轮至少需要 "+(cost*count/10000).toFixed(4));
  return {cost,limit,maximum:limit*cost,base:count*cost};
}

export async function direct(config,plans,io){
  const chosen=[...(io.prefix||[])];
  const {limit,cost}=quote(config,plans.length-chosen.length);
  let sent=0;
  for(let i=chosen.length;i<plans.length;i++){
    const plan=plans[i];
    for(let retry=0;;retry++){
      io.check();
      if(sent>=limit)throw Error("已到提交上限");
      const image=plan.image??chosen[plan.anchor]?.last;
      if(plan.anchor!=null&&!image)throw Error("接续镜头缺少末帧");
      const entry={index:i,attempt:retry+1,sent:++sent,limit,estimate:sent*cost};
      // No catch/retry around paid creates. Only a completed, inspected take may trigger a retake.
      const take=await io.shoot(plan,image,entry);
      io.check();
      const spare=limit-sent-(plans.length-i-1);
      if(!take.reason){chosen.push(take);break;}
      if(retry>=config.retakes||spare<=0)
        throw Error("第 "+(i+1)+" 镜未通过检查（"+take.reason+"），没有剩余重拍额度。保留已完成片段。");
    }
  }
  return chosen;
}
