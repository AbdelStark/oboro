import StableTerms
import AttentionDot

/-! Exact grouped-query attention for a growing history of BF16 rows.
Each group of four query heads reads the same key and value head. -/
namespace CausalHeads
open ProjectionBlock (Vec KV History Operators)
open Bf16Grid (Word value exponent negative rounded)
open TensorRows (word)
open BinaryRounding (sign finite)
open RotaryWords (mapped)
open AttentionDot (dot scale finiteDot)
noncomputable section

set_option maxHeartbeats 850000
set_option exponentiation.threshold 800
set_option maxRecDepth 8192

abbrev Head := Fin 32
abbrev Group := Fin 8
abbrev Lane := Fin 128
variable {q k v ys : Vec} {h : History} {i j : ℕ} {a : Head} {b : Group}
variable {t : StableTerms.Table}

def group (a : Head) : Group := ⟨a.val/4,by omega⟩
def index (b : Group) (g : Fin 4) : Head := ⟨b.val*4+g.val,by omega⟩

theorem grouped (b : Group) (g : Fin 4) :
    group (index b g) = b ∧ (index b g).val%4 = g.val := by
  unfold group index
  rw [Fin.ext_iff]
  simp only
  omega

theorem flat (a : Head) :
    index (group a) ⟨a.val%4,by omega⟩ = a := by
  rw [Fin.ext_iff]
  simp only [index,group]
  omega

def chunk (i : ℕ) (xs : Vec) := (xs.drop (128*i)).take 128

theorem size {xs : Vec} (ok : 128*(i+1) ≤ xs.length) : (chunk i xs).length = 128 := by
  rw [chunk,List.length_take,List.length_drop]
  omega

theorem entry {xs : Vec} (ok : 128*(i+1) ≤ xs.length) (j : Lane) :
    (chunk i xs)[j.val]? = xs[128*i+j.val]? ∧ 128*i+j.val < xs.length := by
  have fit : j.val < (chunk i xs).length := by rw [size ok]; exact j.isLt
  have pos : 128*i+j.val < xs.length := by omega
  rw [List.getElem?_eq_getElem fit,List.getElem?_eq_getElem pos]
  simp only [chunk,List.getElem_take,List.getElem_drop]
  exact ⟨trivial,pos⟩

def row (b : Group) (p : KV) : KV := (chunk b.val p.1,chunk b.val p.2)
def cache (b : Group) (h : History) := h.map (row b)

theorem append (b : Group) (h : History) (p : KV) :
    cache b (h ++ [p]) = cache b h ++ [row b p] := by simp [cache]

theorem bindRow (b : Group) (h : History) (p : KV) (atRow : h[i]? = some p)
    (key : p.1.length = 1024) (val : p.2.length = 1024) (j : Lane) :
    (cache b h)[i]? = some (row b p) ∧ (row b p).1.length = 128 ∧
    (row b p).2.length = 128 ∧
    (row b p).1[j.val]? = p.1[128*b.val+j.val]? ∧
    (row b p).2[j.val]? = p.2[128*b.val+j.val]? := by
  have l : 128*(b.val+1) ≤ p.1.length := by omega
  have r : 128*(b.val+1) ≤ p.2.length := by omega
  rw [cache,List.getElem?_map,atRow]
  exact ⟨rfl,size l,size r,(entry l j).1,(entry r j).1⟩

def logit (q : Vec) (z : KV) := (dot q z.1).map scale

def lane (probs : Vec) (c : History) (j : Lane) : Option Word := do
  let col ← c.mapM (fun kv => kv.2[j.val]?)
  dot probs col

def applyValues (probs : Vec) (c : History) : Option Vec :=
  (List.finRange 128).mapM (lane probs c)

def attend (t : StableTerms.Table) (q : Vec) (c : History) : Option Vec := do
  let scores ← c.mapM (logit q)
  match c with
  | [] => none
  | [p] => some p.2
  | _ :: _ :: _ =>
    let probs ← StableTerms.softmax t scores
    applyValues probs c

def head (t : StableTerms.Table) (q : Vec) (h : History) (a : Head) :=
  attend t (chunk a.val q) (cache (group a) h)

def context (t : StableTerms.Table) (q : Vec) (h : History) : Option Vec :=
  ((List.finRange 32).mapM (head t q h)).map List.flatten

theorem first (t : StableTerms.Table) (q : Vec) (p : KV) :
    attend t q [p] = some ys ↔ (∃ z, dot q p.1 = some z) ∧ ys = p.2 := by
  simp only [attend,List.mapM_cons,List.mapM_nil,logit,Option.bind_eq_bind,
    Option.bind_eq_some_iff,Option.pure_def,Option.some.injEq,Option.map_eq_some_iff]
  grind

theorem column {c : History} {probs : Vec} (j : Lane)
    (ev : applyValues probs c = some ys) :
    ys.length = 128 ∧ ∃ col z, c.mapM (fun kv => kv.2[j.val]?) = some col ∧
      dot probs col = some z ∧ ys[j.val]? = some z := by
  obtain ⟨eq,ok⟩ := List.forall₂_iff_get.mp (mapped ev)
  have f : j.val < (List.finRange 128).length := by simp
  have fit : j.val < ys.length := eq ▸ f
  have step := ok j.val f fit
  rw [List.get_eq_getElem,List.get_eq_getElem,List.getElem_finRange] at step
  change lane probs c j = _ at step
  obtain ⟨col,m,p⟩ := Option.bind_eq_some_iff.mp step
  exact ⟨by simpa using eq.symm,col,_,m,p,List.getElem?_eq_getElem fit⟩

theorem many (t : StableTerms.Table) (q : Vec) (c : History)
    (two : 2 ≤ c.length) (ev : attend t q c = some ys) :
    ys.length = 128 ∧ c.length ≤ 1024 ∧
    ∃ scores probs, List.Forall₂ (fun kv y => ∃ z, dot q kv.1 = some z ∧
        exponent z ≠ 255 ∧ y = scale z) c scores ∧
      StableTerms.softmax t scores = some probs ∧ probs.length = c.length ∧
      applyValues probs c = some ys := by
  match c with
  | [] | [_] => simp at two
  | p :: r :: tail =>
    simp only [attend,Option.bind_eq_bind,Option.bind_eq_some_iff] at ev
    obtain ⟨scores,l,probs,s,y⟩ := ev
    have rows := mapped l
    obtain ⟨length,zs,e,v,_⟩ := StableTerms.normalizedRows s
    obtain ⟨_,_,_,items,_⟩ := StableTerms.observed e
    have lim := rows.length_eq.trans items.length_eq
    refine ⟨(column 0 y).1,lim.trans_le v.1,scores,probs,?_,s,length.trans rows.length_eq.symm,y⟩
    refine List.Forall₂.imp (fun a b f => ?_) rows
    obtain ⟨z,dotOk,rfl⟩ := Option.map_eq_some_iff.mp f
    exact ⟨z,dotOk,(finiteDot dotOk).1,rfl⟩

def full (h : History) := ∀ p ∈ h, p.1.length = 1024 ∧ p.2.length = 1024

theorem extended {p : KV} (prior : full h) (key : p.1.length = 1024)
    (val : p.2.length = 1024) : full (h ++ [p]) := by
  intro z hz
  rcases List.mem_append.mp hz with m|m
  · exact prior z m
  · rw [List.mem_singleton.mp m]
    exact ⟨key,val⟩

theorem headSize (ok : full h) (ev : head t q h a = some ys) : ys.length = 128 := by
  match h with
  | [] => simp [head,attend,cache] at ev
  | [p] =>
    have fit := (ok p (by simp)).2
    rw [(first _ _ _).mp ev |>.2]
    exact size (by omega)
  | p :: r :: tail =>
    apply (many t (chunk a.val q) (cache (group a) (p::r::tail)) (by simp [cache]) ev).1

theorem linear {rows : List Vec} (ok : ∀ v ∈ rows, v.length = 128) :
    rows.flatten.length = 128*rows.length ∧
    ∀ i r, rows[i]? = some r → ∀ j : Lane, rows.flatten[128*i+j.val]? = r[j.val]? := by
  induction rows with
  | nil => simp
  | cons r rs ih =>
    obtain ⟨eq,h⟩ := ih (fun v m => ok v (List.mem_cons_of_mem _ m))
    have sz := ok r (by simp)
    rw [List.flatten_cons,List.length_append,sz,eq,List.length_cons]
    refine ⟨by omega,?_⟩
    rintro (_|i) v e j
    · simp only [List.getElem?_cons_zero,Option.some.injEq] at e
      rw [← e,Nat.mul_zero,Nat.zero_add,List.getElem?_append_left (by omega)]
    · simp only [List.getElem?_cons_succ] at e
      rw [List.getElem?_append_right (by omega),sz,show 128*(i+1)+j.val-128 = 128*i+j.val by omega]
      exact h _ _ e j

theorem ordered (ok : full h) (ev : context t q h = some ys) :
    ys.length = 4096 ∧ ∀ a : Head, ∃ v, head t q h a = some v ∧ v.length = 128 ∧
      ∀ j : Lane, ys[128*a.val+j.val]? = v[j.val]? := by
  obtain ⟨rows,done,rfl⟩ := Option.map_eq_some_iff.mp ev
  obtain ⟨eq,read⟩ := List.forall₂_iff_get.mp (mapped done)
  rw [List.length_finRange] at eq
  have fit (i : ℕ) (u : i < rows.length) :
      head t q h ⟨i,by omega⟩ = some rows[i] := by
    have e := read i (by simp; omega) u
    rw [List.get_eq_getElem,List.get_eq_getElem,List.getElem_finRange] at e
    exact e
  have sz (v) (m : v ∈ rows) : v.length = 128 := by
    obtain ⟨i,rfl⟩ := List.mem_iff_get.mp m
    exact headSize ok (fit i.val i.isLt)
  obtain ⟨len,access⟩ := linear sz
  refine ⟨by omega,fun a => ?_⟩
  have bound : a.val < rows.length := by omega
  exact ⟨_,fit a.val bound,headSize ok (fit a.val bound),access _ _ (List.getElem?_eq_getElem bound)⟩

open ProjectionBlock (Layer role oracle run rotated)
variable {rot : RotaryWords.Table}
variable {rms : Vec → EmbeddingPaths.Row → Option Vec} {silu : Word → Option Word}
variable {x : ModelImage.Image} {f : WeightRows.Files} {l : Layer} {next : History}

def ops (rot : RotaryWords.Table) (t : StableTerms.Table)
    (rms : Vec → EmbeddingPaths.Row → Option Vec) (silu : Word → Option Word) :
    Operators := ⟨rms,silu,RotaryWords.rotate rot,context t⟩

theorem preserve {w : Vec} (ev : rotated (ops rot t rms silu) h v = some w) :
    w.length = v.length := by
  rw [rotated] at ev
  split at ev
  · rw [Option.some.inj ev]
  · obtain ⟨_,_,len,_⟩ := RotaryWords.rotated (t := rot) ev
    exact len

theorem update {z : Vec} (ok : full h) (query : q.length = 4096)
    (key : k.length = 1024) (val : v.length = 1024)
    (ev : ProjectionBlock.attend (ops rot t rms silu) h q k v = some (z,next)) :
    full next ∧ next.length = h.length + 1 ∧ z.length = 4096 ∧
    ∃ qq kk, rotated (ops rot t rms silu) h q = some qq ∧ qq.length = 4096 ∧
      rotated (ops rot t rms silu) h k = some kk ∧ next = h ++ [(kk,v)] ∧
      ∀ a : Head, ∃ y, head t qq next a = some y ∧
        ∀ j : Lane, z[128*a.val+j.val]? = y[j.val]? := by
  simp only [ProjectionBlock.attend,Option.bind_eq_bind,Option.bind_eq_some_iff,
    Option.pure_def,Option.some.injEq,Prod.mk.injEq] at ev
  obtain ⟨qq,u,kk,w,c,e,_,s,rfl,rfl⟩ := ev
  rw [ProjectionBlock.valid] at s
  split at s
  · cases s
    have grow := extended (p := (kk,v)) ok ((preserve w).trans key) val
    have a := ordered (t := t) grow e
    refine ⟨grow,by simp,a.1,qq,kk,u,(preserve u).trans query,w,rfl,fun i => ?_⟩
    obtain ⟨y,d,_,eq⟩ := a.2 i
    exact ⟨y,d,eq⟩
  · contradiction

theorem entries {r : TileMap.Role} (ev : oracle f r q = some ys) :
    ys.length = TileMap.total r := by
  have e := (mapped ev).length_eq.symm
  simpa only [List.length_finRange] using e

theorem block (ok : full h)
    (ev : run (ops rot t rms silu) x f l v h = some (ys,next)) :
    full next ∧ next.length = h.length + 1 ∧
    ∃ qq z : Vec, qq.length = 4096 ∧ z.length = 4096 ∧
      ∀ a : Head, ∃ y, head t qq next a = some y ∧
        ∀ j : Lane, z[128*a.val+j.val]? = y[j.val]? := by
  simp only [run,Option.bind_eq_bind,Option.bind_eq_some_iff,Option.pure_def,
    Option.some.injEq,Prod.mk.injEq,Prod.exists] at ev
  obtain ⟨_,_,_,q0,_,k0,_,v0,z,_,att,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,_,rfl⟩ := ev
  have qe := (entries q0).trans (ProjectionBlock.dimensions l 0).2
  have ke := (entries k0).trans (ProjectionBlock.dimensions l 1).2
  have ve := (entries v0).trans (ProjectionBlock.dimensions l 2).2
  obtain ⟨g,n,c,qq,_,_,lq,_,_,u⟩ := update ok qe ke ve att
  exact ⟨g,n,qq,z,lq,c,u⟩

end
end CausalHeads
