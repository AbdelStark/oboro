import ScheduleTable

/-! Remap the per-worker UInt16 IDs through one checked lookup
per ID. Both dictionaries are built by successive inserts. -/
namespace ScheduleRemap
open ScheduleDirectory ScheduleTable
noncomputable section
set_option maxHeartbeats 600000
set_option maxRecDepth 8192

def translate (path : List UInt16) (ids : List UInt16) :=
  ids.mapM fun i => path[i.toNat]?

theorem complete {path ids : List UInt16} {atId : ℕ → ℕ}
    (each : ∀ i u, ids[i]? = some u →
      ∃ v, path[u.toNat]? = some v ∧ v.toNat = atId i) :
    ∃ ys, translate path ids = some ys ∧ ys.length = ids.length ∧
      ∀ i, i < ids.length → (ys[i]?).map UInt16.toNat = some (atId i) := by
  induction ids generalizing atId with
  | nil => exact ⟨[],rfl,rfl,by simp⟩
  | cons u us ih =>
    obtain ⟨v,hv,eq⟩ := each 0 u rfl
    obtain ⟨vs,hvs,len,same⟩ := ih (atId := fun i => atId (i+1)) (fun i j h => each (i+1) j h)
    refine ⟨v::vs,?_,by simp [len],?_⟩
    · unfold translate at hvs ⊢
      simp only [List.mapM_cons,hvs,hv]
      rfl
    intro i hi
    cases i with
    | zero => exact congrArg some eq
    | succ i => exact same i (Nat.lt_of_succ_lt_succ hi)

def merge (t : Table) (chunk : List Fields) : Option (Table × List UInt16) := do
  let (worker, ids) ← store empty chunk
  let (next, path) ← store t worker.entries.toList
  let out ← translate path ids
  return (next,out)

def Represents (chunk : List Key) (ys : List UInt16) (f : ℕ → ℕ) :=
  ys.length = chunk.length ∧ ∀ j, j < chunk.length →
    (ys[j]?).map UInt16.toNat = some (f j)

theorem one {t : Table} {d : List Key} (valid : Valid d t) (chunk : List Key) :
    ∃ t' ys, merge t (chunk.map fields) = some (t',ys) ∧ Valid (join d chunk) t' ∧
      Represents chunk ys (remap d chunk) := by
  obtain ⟨worker,w,ok⟩ := run initial chunk
  obtain ⟨next,n,final⟩ := run valid (entries chunk)
  let ids := (pack [] chunk).2.map UInt16.ofNat
  let path := (pack d (entries chunk)).2.map UInt16.ofNat
  have length : ids.length = chunk.length := by
    have eq := congrArg List.length (ordered [] chunk (by simp)).2.2
    simpa only [ids,List.length_map] using eq
  have each : ∀ i u, ids[i]? = some u →
      ∃ v, path[u.toNat]? = some v ∧ v.toNat = remap d chunk i := by
    intro i u hi
    have small := (List.getElem?_eq_some_iff.mp hi).choose.trans_eq length
    have hit := List.getElem?_eq_getElem small
    obtain ⟨first,val⟩ := atIndex (d := []) (by simp) hit
    have step : (entries chunk)[index [] chunk i]? = some chunk[i] :=
      (read_id (d := []) (by simp) hit).1
    have eq : u = _ := Option.some.inj (hi.symm.trans first)
    rw [eq,val]
    exact ⟨_,atIndex valid.1 step⟩
  obtain ⟨ys,same,len,correct⟩ := complete each
  refine ⟨next,ys,?_,final,len.trans length,fun j h => correct j (h.trans_eq length.symm)⟩
  have vec : worker.entries.toList = (entries chunk).map fields := by
    simp [ok.2.1,entries]
  unfold ids path at same
  simp [merge,w,vec,n,same]

def collect (t : Table) : List (List Fields) → Option (Table × List (List UInt16))
  | [] => some (t,[])
  | chunk::chunks => do
    let (u,ids) ← merge t chunk
    let (v,rest) ← collect u chunks
    return (v,ids::rest)

theorem orderedChunks {t : Table} {d : List Key} (valid : Valid d t) (cs : List (List Key)) :
    ∃ t' out, collect t (cs.map (List.map fields)) = some (t',out) ∧
      Valid (cs.foldl join d) t' ∧ out.length = cs.length ∧
      ∀ i c, cs[i]? = some c → ∃ ys, out[i]? = some ys ∧
        Represents c ys (remap ((cs.take i).foldl join d) c) := by
  induction cs generalizing t d with
  | nil => exact ⟨t,[],rfl,valid,rfl,by simp⟩
  | cons c cs ih =>
    obtain ⟨u,ids,h,ok,rep⟩ := one valid c
    obtain ⟨v,rest,tail,good,len,restIds⟩ := ih ok
    refine ⟨v,ids::rest,by simp [collect,h,tail],good,by simp [len],?_⟩
    intro i chunk edge
    cases i with
    | zero =>
      have same : c = chunk := Option.some.inj edge
      subst chunk
      exact ⟨ids,rfl,rep⟩
    | succ i =>
      simpa only [List.take_succ_cons,List.foldl_cons,List.getElem?_cons_succ] using
        restIds i chunk edge

def fetch (out : List (List UInt16)) (i j : ℕ) :=
  (out[i]?.bind fun xs => xs[j]?).map UInt16.toNat

theorem built (cs : List (List Key)) :
    ∃ t out, collect empty (cs.map (List.map fields)) = some (t,out) ∧
      Valid (directory cs) t ∧ out.length = cs.length ∧
      ∀ i c, cs[i]? = some c → ∀ j k, c[j]? = some k →
        fetch out i j = some (lookup cs i j) ∧
          t.entries[lookup cs i j]? = some (fields k) := by
  obtain ⟨t,out,eq,valid,len,each⟩ := orderedChunks initial cs
  refine ⟨t,out,eq,valid,len,?_⟩
  intro i c worker j k hit
  obtain ⟨ys,e,_,rep⟩ := each i c worker
  constructor
  · rw [fetch,e,Option.bind_some,lookup,worker,Option.getD_some]
    exact rep j (List.getElem?_eq_some_iff.mp hit).choose
  · change Valid (directory cs) t at valid
    rw [valid.2.1,List.getElem?_toArray,List.getElem?_map,(lookup_ok worker hit).1]
    rfl

end
end ScheduleRemap
