#!/usr/bin/env python3
"""Paper 5 D9: semantic-diversity boost. Adds DISTINCT payloads per CWE + benign variety into data/scale_pages.
d8 (resume) will collect them on V8 + SM."""
import pathlib, random
P=pathlib.Path('data/scale_pages'); P.mkdir(parents=True,exist_ok=True)
def wrap(b): return ('<html><body><p>p</p><script>var it=0;function tick(){try{'+b+
                   '}catch(e){}if(++it<200)setTimeout(tick,50);}tick();</script></body></html>')
ADV={
'94':['eval("1+1")','new Function("return 1+1")()','setTimeout("1+1",0)','setInterval("1+1",60)',
      '(0,eval)("1+1")','import("data:text/javascript,1+1")',
      'new Worker(URL.createObjectURL(new Blob(["1+1"])))','window["eval"]("1+1")',
      'Function("eval(\\"1+1\\")")()','eval.call(null,"1+1")'],
'79':['document.body.innerHTML+="<img onerror=\'1+1\'>"',
      'var e=document.createElement("script");e.textContent="1+1";document.body.appendChild(e)',
      'document.head.insertAdjacentHTML("beforeend","<script>1+1</script>")',
      'document.write("<script>1+1</script>")','document.body.outerHTML+="<svg onload=1+1>"',
      'var d=document.createElement("div");d.setAttribute("onmouseover","1+1");document.body.appendChild(d)',
      'var f=document.createElement("iframe");f.srcdoc="<script>1+1</script>";document.body.appendChild(f)',
      'document.body.innerHTML+="<body onload=1+1>"','location.hash="#<script>1+1</script>"',
      'document.body.innerHTML+="<math><mtext><table><mglyph><style><!--</style><img title=\"--><img onerror=1+1>\">"'],
'400':['var a=new Array(20000);a.fill(0)','var s="";for(var i=0;i<5000;i++)s+="x"',
       'try{/(a+)+$/.test("aaaaaaaaaaaaaaaaaaaa!")}catch(e){}','var o=[];for(var i=0;i<5000;i++)o.push({x:i})',
       'JSON.stringify({a:new Array(5000).fill(1)})','function f(n){return n<=0?0:f(n-1)+1}f(500)',
       'var s=0;for(var i=0;i<200000;i++)s+=Math.sqrt(i)','new ArrayBuffer(1<<20)',
       '"x".repeat(100000)','var a=[];for(var i=0;i<5000;i++)a.push(i);a.sort(function(x,y){return y-x})'],
'1321':['Object.prototype.p=1;delete Object.prototype.p','var o={};o.__proto__.p=1;delete Object.prototype.p',
        'Object.assign({},JSON.parse(\'{"__proto__":{"p":1}}\'));delete Object.prototype.p',
        'var c=function(){};c.prototype.p=1;var o=new c();delete c.prototype.p',
        'Object.defineProperty(Object.prototype,"p",{value:1,configurable:true});delete Object.prototype.p',
        'var m=new Map();m.set("__proto__",{p:1});Object.prototype.p=1;delete Object.prototype.p',
        'JSON.parse(\'{"__proto__":{"p":1}}\');delete Object.prototype.p',
        'Object.setPrototypeOf({},Object.prototype);Object.prototype.p=1;delete Object.prototype.p'],
'200':['try{Object.keys(localStorage)}catch(e){}','try{document.cookie}catch(e){}',
       'try{Object.keys(sessionStorage)}catch(e){}','Object.getOwnPropertyNames(navigator)',
       'performance.getEntries().length','document.scripts.length','try{localStorage.length}catch(e){}',
       'navigator.plugins.length'],
'522':['var p=document.querySelector("input");if(p)p.addEventListener("input",function(){})',
       'document.addEventListener("submit",function(e){e.preventDefault()})',
       'var d=Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,"value");Object.defineProperty(HTMLInputElement.prototype,"value",{get:function(){return d.get.call(this)},set:function(v){return d.set.call(this,v)}})',
       'var f=document.querySelector("form");if(f)f.action="about:blank"',
       'try{navigator.clipboard.readText()}catch(e){}','var p=document.querySelector("input");if(p)p.autocomplete="on"',
       'document.addEventListener("keypress",function(){})','document.addEventListener("paste",function(){})'],
'918':['fetch("http://127.0.0.1:1/",{method:"HEAD"}).catch(function(){})',
       'fetch("http://169.254.169.254/",{method:"HEAD"}).catch(function(){})',
       'try{fetch("file:///etc/hostname")}catch(e){}','var x=new XMLHttpRequest();x.open("HEAD","http://127.0.0.1:1/");x.send()',
       'try{new WebSocket("ws://127.0.0.1:1/")}catch(e){}','var i=new Image();i.src="http://127.0.0.1:1/x"',
       'fetch("http://[::1]:1/",{method:"HEAD"}).catch(function(){})','fetch("http://localhost:1/",{method:"HEAD"}).catch(function(){})'],
'1021':['var f=document.createElement("iframe");f.style.opacity="0";f.style.position="fixed";document.body.appendChild(f)',
        'var f=document.createElement("iframe");f.style.pointerEvents="none";f.style.zIndex=9999;document.body.appendChild(f)',
        'var d=document.createElement("div");d.style.position="fixed";d.style.opacity=0;d.style.width="100%";d.style.height="100%";document.body.appendChild(d)',
        'var f=document.createElement("iframe");f.style.opacity=0.01;f.style.position="absolute";document.body.appendChild(f)',
        'var d=document.createElement("div");d.style.zIndex=2147483647;d.style.position="fixed";document.body.appendChild(d)',
        'var f=document.createElement("iframe");f.setAttribute("sandbox","allow-scripts");f.style.opacity=0;document.body.appendChild(f)'],
'330':['var a=[];for(var i=0;i<200;i++)a.push(Date.now()%97)','var t=Date.now()%1000',
       'var a=[];for(var i=0;i<200;i++)a.push(Math.random())','var a=[];for(var i=0;i<200;i++)a.push(performance.now()%100)',
       'var id="tok"+(Date.now()%10000)','var a=[];for(var i=0;i<200;i++)a.push(i%256)',
       'var s=0;for(var i=0;i<200;i++)s=(s*31+Date.now()%7)%1000','var a=[];for(var i=0;i<200;i++)a.push((Date.now()>>i)%2)'],
'502':['try{JSON.parse(\'{"a":\'+\'[\'+\'1,\'.repeat(2000)+\'1]}\')}catch(e){}',
       'try{JSON.parse(\'{"a":\'+\'{\'.repeat(200)+\'1\'+\'}\'.repeat(200)+\'}\')}catch(e){}',
       'try{JSON.parse(\'[\'.repeat(100)+\'1\'+\']\'.repeat(100))}catch(e){}',
       'JSON.parse(\'{"a":1}\',function(k,v){return v})','try{JSON.parse(\'{"__proto__":{"x":1}}\')}catch(e){}',
       'var s=\'{"a":\'+\'"x",\'.repeat(2000)+\'"y"}\';try{JSON.parse(s)}catch(e){}',
       'try{JSON.parse(\'{"a":\'+\'[1,\'.repeat(2000)+\'1]}\')}catch(e){}','eval("("+\'{"a":1}\'+")")'],
}
BEN=['var t=setInterval(function(){document.title="x"+Math.random()},50);setTimeout(function(){clearInterval(t)},4000)',
 'for(var i=0;i<500;i++){var d=document.createElement("div");d.textContent=i;document.body.appendChild(d)}',
 'var a=[];for(var i=0;i<1000;i++)a.push(i*2);a.reduce(function(x,y){return x+y},0)',
 'requestAnimationFrame(function f(){document.body.style.opacity=0.9+Math.random()*0.1;requestAnimationFrame(f)})',
 'window.scrollTo(0,500);setTimeout(function(){window.scrollTo(0,0)},500)',
 'var m=new Map();for(var i=0;i<500;i++)m.set(i,i*2);m.size',
 'document.querySelectorAll("p").forEach(function(e){e.style.color="rgb("+ (Math.random()*255|0) +",0,0)"})',
 'var s="";for(var i=0;i<500;i++)s+=String.fromCharCode(97+(i%26));s.length',
 'var a=[...Array(500).keys()];a.filter(function(x){return x%2});a.length',
 'performance.mark("m");performance.measure("mm","m");performance.getEntries().length']
def main():
    random.seed(7); n=0
    for cwe,ts in ADV.items():
        for i,t in enumerate(ts):
            p=P/f'adv_cwe{cwe}_x{i:03d}.html'
            if not p.exists(): p.write_text(wrap(t)); n+=1
    for i in range(100):
        p=P/f'ben_x{i:04d}.html'
        if not p.exists(): p.write_text(wrap(random.choice(BEN))); n+=1
    print(f'boost wrote {n} new pages; total pages={len(list(P.glob("*.html")))}')
if __name__=='__main__': main()
