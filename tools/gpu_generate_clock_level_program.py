#!/usr/bin/env python3
"""Compile pinned020153 inference into safe, fixed-width owned-image operations.
Unsupported syntax fails; all memory/provider effects remain checked Rust.
Original machine-instruction image comparisons validate the resulting program.
"""
from pathlib import Path
from pycparser import c_parser,c_ast
import re, json, hashlib, os, shutil, struct
ROOT = Path(os.environ.get('NV_RS_ANALYSIS_ROOT', '/home/geodd/nvidia-driver/analysis-580.178.04'))
source = next((ROOT / 'decompiled/kernel-rm-all/functions').glob('*/*__nv020153rm.c')).read_text()
text=re.sub(r'/\*.*?\*/','',source,flags=re.S)
text=text.replace('(**(code **)(lVar11 + 0x8c0))','_memory_engine_query')
text='typedef unsigned char byte,undefined1; typedef unsigned short ushort,undefined2;typedef unsigned int uint,undefined4;typedef unsigned long ulong,undefined8;typedef void code();\n'+text
ast=c_parser.CParser().parse(text).ext[-1]
# Types=(widthbits,signed,pointee), all address metadata stays u64, no pointer dereference.
def typ(t):
 if isinstance(t,c_ast.PtrDecl):return (64,False,typ(t.type))
 if isinstance(t,(c_ast.TypeDecl,c_ast.Typename)):return typ(t.type)
 if isinstance(t,c_ast.IdentifierType):
  n=' '.join(t.names);return {'long':(64,True,None),'int':(32,True,None),'uint':(32,False,None),'ulong':(64,False,None),'undefined8':(64,False,None),'undefined4':(32,False,None),'ushort':(16,False,None),'undefined2':(16,False,None),'byte':(8,False,None),'undefined1':(8,False,None),'char':(8,True,None)}[n]
 raise TypeError(type(t))
vars={}
for d in ast.decl.type.args.params+ast.body.block_items:
 if isinstance(d,c_ast.Decl):vars[d.name]=(len(vars),typ(d.type))
template_names={t['symbol'] for t in json.loads((Path(__file__).resolve().parents[1]/'reports/gpu-clock-object-metadata.json').read_text())['templates']}
exprs=[];intern={};ops=[];labels={};fixups=[];calls={}
def emitexpr(op,*args):
 key=(op,*args)
 if key not in intern:intern[key]=len(exprs);exprs.append(key)
 return intern[key]
def ctype(n):
 if isinstance(n,c_ast.ID):return vars[n.name][1] if n.name in vars else (8,False,None) if n.name.startswith('DAT_') else (64,False,None)
 if isinstance(n,c_ast.Cast):return typ(n.to_type)
 if isinstance(n,c_ast.Constant):
  if n.type=='char':return (32,True,None)
  value=int(re.sub(r'[uUlL]+$','',n.value),0);return (64,False,None) if value>0xffffffff else (32,value<=0x7fffffff,None)
 if isinstance(n,c_ast.ArrayRef):return ctype(n.name)[2]
 if isinstance(n,c_ast.UnaryOp):
  t=ctype(n.expr)
  if n.op=='*':return t[2]
  if n.op=='&':return (64,False,t)
  if n.op=='!':return (32,True,None)
  return (max(32,t[0]),t[1],None)
 if isinstance(n,c_ast.BinaryOp):
  a,b=ctype(n.left),ctype(n.right)
  if n.op in ['==','!=','<','||']:return (32,True,None)
  if a[2] is not None:return a
  if b[2] is not None:return b
  width=max(32,a[0],b[0]);return (width,(a[1] if a[0]>b[0] else b[1] if b[0]>a[0] else a[1] and b[1]),None)
 if isinstance(n,c_ast.FuncCall):return (64,False,None) if isinstance(n.name,c_ast.ID) and n.name.name in ('_nv020418rm',) else (32,False,None)
 raise TypeError(type(n))
def address(n):
 if isinstance(n,c_ast.UnaryOp) and n.op=='*':return expr(n.expr)
 if isinstance(n,c_ast.ArrayRef):
  t=ctype(n.name);assert t[2] is not None
  return emitexpr('Add',expr(n.name),emitexpr('Mul',expr(n.subscript),emitexpr('Const',t[2][0]//8),64,False),64,False)
 if isinstance(n,c_ast.ID):return emitexpr('Symbol',n.name)
 raise TypeError(('address',type(n)))
def expr(n):
 if isinstance(n,c_ast.ID):return emitexpr('Var',vars[n.name][0]) if n.name in vars else emitexpr('Symbol',n.name)
 if isinstance(n,c_ast.Constant):return emitexpr('Const',0 if n.type=='char' and n.value=="'\\0'" else int(re.sub('[uUlL]+$','',n.value),0))
 if isinstance(n,c_ast.Cast):return emitexpr('Cast',expr(n.expr),typ(n.to_type)[0],typ(n.to_type)[1])
 if isinstance(n,c_ast.ArrayRef):return emitexpr('Read',address(n),ctype(n)[0],ctype(n)[1])
 if isinstance(n,c_ast.UnaryOp):
  if n.op=='&':return address(n.expr)
  if n.op=='*':return emitexpr('Read',expr(n.expr),ctype(n)[0],ctype(n)[1])
  return emitexpr({'-':'Neg','!':'Not','~':'BitNot'}[n.op],expr(n.expr),ctype(n)[0],ctype(n)[1])
 if isinstance(n,c_ast.BinaryOp):
  a,b=expr(n.left),expr(n.right);at,bt=ctype(n.left),ctype(n.right)
  if n.op=='+':
   if at[2] is not None:b=emitexpr('Mul',b,emitexpr('Const',at[2][0]//8),64,False)
   elif bt[2] is not None:a=emitexpr('Mul',a,emitexpr('Const',bt[2][0]//8),64,False)
  return emitexpr({'+':'Add','*':'Mul','&':'And','|':'Or','<<':'Shl','==':'Eq','!=':'Ne','<':'Lt','||':'BoolOr'}[n.op],a,b,ctype(n)[0],ctype(n)[1])
 if isinstance(n,c_ast.FuncCall):
  assert isinstance(n.name,c_ast.ID);name=n.name.name
  calls.setdefault(name,len(calls));args=tuple(expr(x) for x in (n.args.exprs if n.args else []))
  return emitexpr('Call',calls[name],args)
 raise TypeError(('expr',type(n)))
def op(*v):ops.append(v);return len(ops)-1
def statement(n):
 if isinstance(n,c_ast.Compound):
  for v in n.block_items or []:statement(v)
 elif isinstance(n,c_ast.Decl):pass
 elif isinstance(n,c_ast.If):
  branch=op('Branch',expr(n.cond),None,None);then=len(ops);statement(n.iftrue);end=op('Goto',None);otherwise=len(ops)
  if n.iffalse:statement(n.iffalse)
  ops[branch]=('Branch',ops[branch][1],then,otherwise);ops[end]=('Goto',len(ops))
 elif isinstance(n,c_ast.Goto):fixups.append((op('Goto',None),n.name))
 elif isinstance(n,c_ast.Label):labels[n.name]=len(ops);statement(n.stmt)
 elif isinstance(n,c_ast.Assignment):
  assert n.op=='='
  if isinstance(n.lvalue,c_ast.ID):
   i,t=vars[n.lvalue.name];op('SetVar',i,expr(n.rvalue),t[0],t[1])
  else:
   value=n.rvalue
   if isinstance(value,c_ast.UnaryOp) and value.op=='&':value=value.expr
   kind='ObjectHeader' if isinstance(value,c_ast.ID) and value.name in template_names else 'NodeHeader' if isinstance(value,c_ast.ID) and value.name in {'_nv021328rm','_nv021329rm','_nv021360rm','_nv021362rm'} else 'Store'
   op(kind,address(n.lvalue),ctype(n.lvalue)[0],expr(n.rvalue))
 elif isinstance(n,c_ast.FuncCall):op('Eval',expr(n))
 elif isinstance(n,c_ast.Return):assert n.expr is None;op('Return')
 else:raise TypeError(('statement',type(n)))
statement(ast.body)
for index,label in fixups:ops[index]=('Goto',labels[label])
d={'source_sha256':hashlib.sha256(source.encode()).hexdigest(),'variables':vars,'exprs':exprs,'ops':ops,'calls':calls}

print(len(vars),'variables',len(exprs),'exprs',len(ops),'ops','calls',calls)
# Runtime image program: fixed-width, checked-address operations, no native code.
import argparse,subprocess
from elftools.elf.elffile import ELFFile
r=Path(__file__).resolve().parents[1];parser=argparse.ArgumentParser();parser.add_argument('--check',action='store_true');options=parser.parse_args()
P=ROOT/'extracted/kernel/nvidia/nv-kernel.o_binary';artifact_sha=hashlib.sha256(P.read_bytes()).hexdigest();assert artifact_sha=='5269a23ffba19a17fe16f076463e7ad4151254659441d1711bee6c6221ff6f4b'
with P.open('rb') as f:
 elf=ELFFile(f);syms=list(elf.get_section_by_name('.symtab').iter_symbols());byname={s.name:s for s in syms};bases={elf.get_section_index('.text'):0x0616f810,elf.get_section_index('.rodata'):0x0111d660};globals={s.name:bases[s['st_shndx']]+s['st_value'] for s in syms if s['st_shndx'] in bases};rels={r['r_offset']:r for r in elf.get_section_by_name('.rela.rodata').iter_relocations()};raw=elf.get_section_by_name('.rodata').data();headers={}
 for s in syms:
  if s['st_shndx']!=elf.get_section_index('.rodata') or s['st_size']!=64 or not s.name.startswith('_nv0213'):continue
  values=[]
  for off in range(s['st_value'],s['st_value']+64,8):
   rel=rels.get(off)
   if rel is None:values.append(struct.unpack_from('<Q',raw,off)[0])
   else:
    target=syms[rel['r_info_sym']];values.append(bases[target['st_shndx']]+target['st_value']+rel['r_addend'])
  headers[globals[s.name]]=values
code='// Generated from pinned full020153 AST, exact ELF identities and relocations.\n#[rustfmt::skip]\nconst EXPRESSIONS:&[Expression]=&[\n'
for node in exprs:
 op,*args=node
 if op=='Symbol':
  name=args[0];value=int(name[4:],16) if name.startswith('DAT_') else globals[name];op='Const';args=[value]
 if op=='Call':args=[args[0],'&['+','.join(map(str,args[1]))+']']
 code+='Expression::'+op+'('+','.join(str(v).lower() if not isinstance(v,str) else v for v in args)+'),\n'
code+='];\n#[rustfmt::skip]\nconst OPERATIONS:&[Operation]=&[\n'
for node in ops:
 op,*args=node
 # Ambiguous same-spelled020592 is resolved from actual current header slot18.
 if op=='Store' and exprs[args[2]]==('Symbol','_nv020592rm'):op='HeaderSlot18'
 code+='Operation::'+op+('('+','.join(str(v).lower() for v in args)+')' if args else '')+',\n'
code+='];\n#[rustfmt::skip]\nconst PROGRAM_HEADERS:&[(u64,[u64;8])]=&[\n'
for key,values in sorted(headers.items()):code+='('+str(key)+',['+','.join(map(str,values))+']),\n'
code+='];\n'
code+='const NODE_HEADERS:[u64;4]=['+','.join(str(globals[n]) for n in ['_nv021328rm','_nv021329rm','_nv021360rm','_nv021362rm'])+'];\n'
for key in ['param_1','param_2','param_3','param_4','param_5','unaff_RBP']:code+='const VAR_'+key.upper()+':usize='+str(vars[key][0])+';\n'
code+='const LOCAL_COUNT:usize='+str(len(vars))+';\n'
for name in ['_nv021326rm','_nv021357rm','_nv021342rm']:code+='const TEMPLATE_'+name[3:9]+':u64='+str(globals[name])+';\n'
# Format only small trailing declarations; skip tables for stable bounded source.
rustfmt = os.environ.get('RUSTFMT')
if not rustfmt:
    rustup = shutil.which('rustup')
    if rustup:
        rustup = os.path.abspath(rustup)
        res = subprocess.run([rustup, 'which', 'rustfmt'], cwd=str(r), capture_output=True, text=True)
        if res.returncode == 0 and res.stdout.strip():
            rustfmt = res.stdout.strip()
if not rustfmt:
    rustfmt = shutil.which('rustfmt')
if not rustfmt:
    channel = re.search(r'channel\s*=\s*"([^"]+)"', (r / 'rust-toolchain.toml').read_text())[1]
    rustup_home = Path(os.environ.get('RUSTUP_HOME', str(Path.home() / '.rustup')))
    rustfmt = str(rustup_home / 'toolchains' / f'{channel}-x86_64-unknown-linux-gnu/bin/rustfmt')
code = subprocess.run([rustfmt, '--edition', '2024'], input=code, text=True, capture_output=True, check=True).stdout
report={'artifact_sha256':artifact_sha,'inferred_c_sha256':hashlib.sha256(source.encode()).hexdigest(),'variables':len(vars),'expressions':len(exprs),'operations':len(ops),'calls':calls,'limits':'Generated fulloriginalinferredC control/store program. Actualboundownedmemory/services and independentoriginalinstructionparity remain required. No native/GPU execution.'}
for dest,content in [(r/'src/nvidia/src/gpu/clock_level_program.rs',code),(r/'reports/gpu-clock-level-program.json',json.dumps(report,indent=2)+'\n')]:
 if options.check:
  if dest.read_text()!=content:raise SystemExit('Stale '+str(dest))
 else:dest.write_text(content)
