import VisitorMiddle

/-! First-seen schedule IDs in an ordered entry vector with an
auxiliary map from (width, mask) to UInt16. -/
namespace ScheduleTable
open ScheduleDirectory
noncomputable section
set_option maxHeartbeats 600000
set_option maxRecDepth 8192

abbrev Fields := ℕ × UInt16

def fields (k : Key) : Fields := (width k, UInt16.ofNat (k.2.val+1))

theorem narrow {n : ℕ} (ok : n < 65536) : (UInt16.ofNat n).toNat = n := by
  change n % 65536 = n
  exact Nat.mod_eq_of_lt ok

theorem read (k : Key) : (fields k).2.toNat = k.2.val+1 := by
  apply narrow
  have bound := Nat.pow_le_pow_right (by decide : 0 < 2)
    (show k.1.val + 1 ≤ 15 from k.1.isLt)
  have := k.2.isLt
  change 2^(k.1.val+1) ≤ 32768 at bound
  omega

theorem faithful : Function.Injective fields := by
  intro i j h
  have fst : i.1 = j.1 := Fin.ext (Nat.succ.inj (congrArg Prod.fst h))
  have snd := congrArg (fun p : Fields => p.2.toNat) h
  change (fields i).2.toNat = (fields j).2.toNat at snd
  rw [read,read] at snd
  exact Sigma.ext fst ((Fin.heq_ext_iff (by rw [fst])).mpr (Nat.succ.inj snd))

structure Table where
  entries : Array Fields
  ids : Fields → Option UInt16

def Valid (d : List Key) (t : Table) :=
  d.Nodup ∧ t.entries = (d.map fields).toArray ∧
  ∀ k, t.ids (fields k) = if k ∈ d then some (UInt16.ofNat (d.idxOf k)) else none

def empty : Table := ⟨#[],fun _ => none⟩

theorem initial : Valid [] empty := by simp [Valid,empty]

def put (t : Table) (k : Fields) : Option (Table × UInt16) :=
  match t.ids k with
  | some i => some (t,i)
  | none =>
    if t.entries.size < 65536 then
      let i := UInt16.ofNat t.entries.size
      some (⟨t.entries.push k,fun p => if p = k then some i else t.ids p⟩,i)
    else none

theorem insert {t : Table} {d : List Key} (valid : Valid d t) (k : Key) :
    ∃ t', put t (fields k) = some (t',UInt16.ofNat (intern d k).2) ∧ Valid (intern d k).1 t' := by
  have ok := (push d k valid.1).2.1
  unfold put
  rw [valid.2.2]
  by_cases seen : k ∈ d
  · exact ⟨t,by simp [seen,intern],by simpa [intern,seen]⟩
  have size : t.entries.size = d.length := by simp [valid.2.1]
  have small : d.length < 65536 :=
    lt_of_le_of_lt (valid.1.length_le_card.trans_eq capacity) (by decide)
  refine ⟨⟨t.entries.push (fields k),fun p =>
      if p = fields k then some (UInt16.ofNat d.length) else t.ids p⟩,
    by simp [size,small,intern,seen],ok,?_,?_⟩
  · simp [valid.2.1,intern,seen]
  intro j
  change (if fields j = fields k then some (UInt16.ofNat d.length) else t.ids (fields j)) = _
  simp only [valid.2.2,faithful.eq_iff]
  by_cases eq : j = k
  · subst j
    simp [intern,seen,List.idxOf_append_of_notMem seen]
  by_cases earlier : j ∈ d
  · simp [intern,seen,earlier,eq,List.idxOf_append_of_mem earlier]
  · simp [intern,seen,earlier,eq]

def store (t : Table) : List Fields → Option (Table × List UInt16)
  | [] => some (t,[])
  | k::ks => do
    let (u,i) ← put t k
    let (v,is) ← store u ks
    return (v,i::is)

theorem run {t : Table} {d : List Key} (valid : Valid d t) (keys : List Key) :
    ∃ t', store t (keys.map fields) =
      some (t',(pack d keys).2.map UInt16.ofNat) ∧ Valid (pack d keys).1 t' := by
  induction keys generalizing d t with
  | nil => exact ⟨t,rfl,valid⟩
  | cons k ks ih =>
    obtain ⟨u,h,same⟩ := insert valid k
    obtain ⟨v,tail,ok⟩ := ih same
    exact ⟨v,by simp [store,pack,h,tail],ok⟩

theorem atIndex {d : List Key} (ok : d.Nodup) {keys : List Key}
    {i : ℕ} {k : Key} (hit : keys[i]? = some k) :
    ((pack d keys).2.map UInt16.ofNat)[i]? =
      some (UInt16.ofNat (index d keys i)) ∧ (UInt16.ofNat (index d keys i)).toNat =
        index d keys i := by
  have eq := congrArg List.length (ordered d keys ok).2.2
  simp only [List.length_map] at eq
  have bound := (List.getElem?_eq_some_iff.mp hit).choose.trans_eq eq.symm
  refine ⟨?_,narrow ((read_id ok hit).2.trans (by decide))⟩
  simp [index,List.getElem?_eq_getElem bound]

theorem raw {w m : ℕ} (ok : Fits w m) :
    fields (code w m) = (w,UInt16.ofNat m) := by
  obtain ⟨a,b⟩ := encoded ok
  rw [fields,a,b]

end
end ScheduleTable
