import PackingWire
import CausalEvaluation

/-! Interpret OBIC using only pinned per-tile data, the raw frames,
the transcript-bound grid descriptions and input row preimages. -/
namespace FrozenDecoder
open Bf16Grid (Word Represents decode)
open PlaneBounds (Pair planes)
open RowBindings (Index)
open JointPrefix (zeros)
open JointInputs (History Bytes)
open DecodedProjection (Tile DecodeTile)
open GroupedPoint (Schedule Start)
open OracleAddress
noncomputable section

set_option maxHeartbeats 600000
set_option exponentiation.threshold 512
set_option maxRecDepth 8192

def le (a : Address) (start width : ℕ) :=
  (BitVec.ofBoolListLE ((a.val.drop (8*start)).take (8*width))).toNat

def bytes (a : Address) : ByteArray :=
  ⟨(List.ofFn (fun j : Fin (a.val.length/8) => (le a j.val 1).toUInt8)).toArray⟩

theorem readAt (a : Address) {start width : ℕ} (p w tail : List Bool)
    (wire : a.val = p ++ w ++ tail) (pre : p.length = 8*start) (size : w.length = 8*width) :
    le a start width = (BitVec.ofBoolListLE w).toNat := by
  apply congrArg (fun l : List Bool => (BitVec.ofBoolListLE l).toNat)
  rw [wire,← pre,← size,List.append_assoc,List.drop_left,List.take_left]

theorem byteAt (a : Address) (j : Fin (a.val.length/8)) :
    (bytes a).data[j.val]? = some (le a j.val 1).toUInt8 := by
  simp [bytes,j.isLt]

/-- Immutable enrollment. The public matrix is in the same split
layout as BaseColumns, including all zero padding. -/
structure Source where
  low : ℕ
  high : ℕ
  width : ℕ
  k : ℕ
  rows : ℕ
  digits : ℕ
  w : Index (zeros high).length → Index (zeros low).length → Index width → Pair

structure Reading where
  input : Address
  grid : ℕ
  digits : ℕ
  packed : PackingWire.Position

def word (r : Reading) (j : ℕ) : Word :=
  ⟨le r.input (2*j) 2 % 65536, Nat.mod_lt _ (by decide)⟩

def blank : Pair := ⟨false,0,0,by decide,by decide⟩

def split (r : Reading) (j : ℕ) :=
  decode (word r j) r.grid (r.grid - Bf16Grid.shift (word r j))

def ready (s : Source) (r : Reading) :=
  r.input.val.length = 16*s.k ∧ r.grid ≤ 260 ∧ 1 ≤ r.digits ∧ r.digits ≤ 8 ∧
  ∀ j < s.k, (split r j).isSome

def read (b : Bytes) (i : ℕ) (p : PackingWire.Position) : Option Reading := do
  let a ← b.rows[i]?
  let e := le b.context (235+73*i) 4
  let digits := le b.context (239+73*i) 1
  return ⟨a,(e+133)%2^32,digits,p⟩

open Classical in
def cohort (s : Source) (b : Bytes) : Option (List Reading) := do
  guard (b.frame.val.length % 8 = 0)
  let positions ← PackingWire.frame s.rows b.rows.length (bytes b.frame)
  guard (positions.size = b.rows.length)
  let events ← (List.range b.rows.length).mapM fun i => do
    let p ← positions[i]?
    read b i p
  if ∀ r ∈ events, ready s r then return events else none

def vector (s : Source) (r : Reading) (j : Index s.width) : Word :=
  if j.val < s.k then word r j.val else 0

def pair (s : Source) (r : Reading) (j : Index s.width) : Pair :=
  if j.val < s.k then (split r j.val).getD blank else blank

theorem faithful {s : Source} {r : Reading} (ok : ready s r) :
    Represents (vector s r) r.grid (pair s r) := by
  intro j
  by_cases live : j.val < s.k
  · obtain ⟨p,hp⟩ := Option.isSome_iff_exists.mp (ok.2.2.2.2 _ live)
    refine ⟨r.grid - Bf16Grid.shift (word r j.val),?_⟩
    simp only [vector,pair,ite_eq_left live,hp,Option.getD_some]
    exact hp
  · refine ⟨0,?_⟩
    simp only [vector,pair,ite_eq_right live]
    rfl

theorem padding (s : Source) (r : Reading) (j : Index s.width) (a : Fin 8) (omitted : s.k ≤ j.val) :
    planes (pair s r) a j = 0 := by
  simp [planes,pair,not_lt.mpr omitted,blank,PlaneBounds.digit]

def ordinal (p : Option (Fin 5114)) := (p.map fun i => i.val+1).getD 0

theorem extent (p : Option (Fin 5114)) : ordinal p < 5115 := by
  cases p <;> simp [ordinal]
  omega

def slot : Option (Fin 5114) ↪ Index (zeros 13).length where
  toFun p := ⟨ordinal p,by
    simp only [zeros,List.length_replicate]
    exact (extent p).trans (by decide)⟩
  inj' := by
    intro x y he
    have same : ordinal x = ordinal y := congrArg Fin.val he
    cases x <;> cases y <;> simp [ordinal] at same ⊢
    exact Fin.ext same

def start (j : ℕ) : Option Start :=
  if j = 0 then some none
  else if h : j-1 < 14 then some (some ⟨j-1,h⟩) else none

theorem location (j : ℕ) (g : Start) (h : start j = some g) : GroupedPoint.offset g = j := by
  unfold start at h
  split at h
  · next hz => cases h; exact hz.symm
  split at h
  · cases h
    simp only [GroupedPoint.offset,Option.map_some,Option.getD_some]
    omega
  · contradiction

/-- 8192 is the empty rank reserved for the padded part. -/
def mask (s : Source) (r : Reading) (rank : Fin 8193) : Schedule := fun j => do
  guard (rank.val < 8192)
  let g ← PackingWire.groupStart r.packed rank.val (s.digits+r.digits-1) j.val
  guard (g ≤ j.val)
  start g

theorem valid (s : Source) (r : Reading) (rank : Fin 8193) : GroupEnvelope.Valid (mask s r rank) := by
  intro j g h
  simp only [mask,guard,bind,Option.bind_eq_some_iff] at h
  obtain ⟨_,_,a,_,_,guarded,eq⟩ := h
  rw [location _ _ eq]
  by_contra no
  simp [no] at guarded

def rankOf (s : Source) (r : Reading) (row : ℕ) : Fin 8193 :=
  if row < s.rows then ⟨min (PackingWire.rank r.packed row) 8192,by omega⟩ else 8192

def table (s : Source) (rows : List Reading) : Tile where
  low := s.low
  high := s.high
  pos := 13
  positions := 5114
  width := s.width
  ranks := 8193
  slot := slot
  w := s.w
  x i := ((rows[i.val]?).map (pair s)).getD (fun _ => blank)
  sched i r := ((rows[i.val]?).map (fun p => mask s p r)).getD (fun _ => none)
  rank i row := ((rows[i.val]?).map (fun p => rankOf s p row.val)).getD 8192
  claim v :=
    if v.1.val < s.rows then
      ((rows[ordinal v.2.1]?).map (fun r =>
        PackingWire.claim r.packed v.1.val (GroupedPoint.offset v.2.2))).getD 0
    else 0

def fromBytes (src : Fin 336 → Source) : DecodeTile := fun tile _ bs => do
  let panels ← bs.mapM (cohort (src tile))
  let rows := panels.flatten
  guard (rows.length = 5115)
  return table (src tile) rows

variable {s : Source} {rows : List Reading} {p : Option (Fin 5114)} {r : Reading}

theorem activation (mem : rows[ordinal p]? = some r) (ok : ready s r) :
    Represents (vector s r) r.grid ((table s rows).x ((table s rows).slot p)) := by
  change Represents _ _ ((rows[ordinal p]?.map (pair s)).getD (fun _ => blank))
  rw [mem]
  exact faithful ok

theorem assigned (mem : rows[ordinal p]? = some r)
    (j : DecodedProjection.Row (table s rows)) :
    DecodedProjection.schedule (table s rows) j p = mask s r (rankOf s r j.val) := by
  change (rows[ordinal p]?.map (fun q => mask s q
    ((rows[ordinal p]?.map (fun t => rankOf s t j.val)).getD 8192))).getD _ = _
  rw [mem]
  rfl

theorem reported (mem : rows[ordinal p]? = some r)
    (j : DecodedProjection.Row (table s rows)) (live : j.val < s.rows) (g : Start) :
    DecodedProjection.claims (table s rows) j p g =
    PackingWire.claim r.packed j.val (GroupedPoint.offset g) := by
  simp only [DecodedProjection.claims,table,ite_eq_left live,mem,Option.map_some,Option.getD_some]

theorem noTail (mem : rows[ordinal p]? = some r)
    (j : DecodedProjection.Row (table s rows)) (pad : s.rows ≤ j.val) (g : Start) :
    DecodedProjection.claims (table s rows) j p g = 0 ∧
    DecodedProjection.schedule (table s rows) j p = fun _ => none := by
  rw [assigned mem]
  constructor
  · simp only [DecodedProjection.claims,table,ite_eq_right (not_lt.mpr pad)]
  funext a
  rw [rankOf,ite_eq_right (not_lt.mpr pad)]
  rfl

theorem noPosition (s : Source) (rows : List Reading) (i : Index (zeros 13).length)
    (j : DecodedProjection.Row (table s rows)) (pad : rows.length ≤ i.val) :
    (table s rows).x i = (fun _ => blank) ∧
    (table s rows).sched i ((table s rows).rank i j) = fun _ => none := by
  simp [table,List.getElem?_eq_none pad]

private theorem mapped {A B : Type} {f : A → Option B} {xs : List A} {ys : List B}
    (ok : xs.mapM f = some ys) : List.Forall₂ (fun x y => f x = some y) xs ys := by
  induction xs generalizing ys with
  | nil => simp at ok; cases ok; exact .nil
  | cons a xs ih =>
    rw [List.mapM_cons] at ok
    obtain ⟨b,hb,rest⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨bs,hbs,eq⟩ := Option.bind_eq_some_iff.mp rest
    cases eq
    exact .cons hb (ih hbs)

def Parsed (b : Bytes) (ps : Array PackingWire.Position) (i : ℕ) (r : Reading) :=
  ∃ x, ps[i]? = some x ∧ read b i x = some r

theorem panel {b : Bytes} (ok : cohort s b = some rows) :
    (∀ x ∈ rows, ready s x) ∧ rows.length = b.rows.length ∧
    ∃ ps, PackingWire.frame s.rows b.rows.length (bytes b.frame) = some ps ∧
      List.Forall₂ (Parsed b ps) (List.range b.rows.length) rows := by
  unfold cohort at ok
  obtain ⟨_,_,a⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨ps,wire,h⟩ := Option.bind_eq_some_iff.mp a
  obtain ⟨_,_,c⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨es,events,d⟩ := Option.bind_eq_some_iff.mp c
  split at d
  · next valid =>
    cases d
    have paired := mapped events
    refine ⟨valid,?_,ps,wire,paired.imp ?_⟩
    · simpa only [List.length_range] using paired.length_eq.symm
    · exact fun _ _ eq => Option.bind_eq_some_iff.mp eq
  · contradiction

private theorem parent {xs : List Bytes} {ys : List (List Reading)} {y : List Reading}
    (pairs : List.Forall₂ (fun x z => cohort s x = some z) xs ys) (mem : y ∈ ys) :
    ∃ b, cohort s b = some y := by
  induction pairs with
  | nil => contradiction
  | cons h _ ih =>
    rcases List.mem_cons.mp mem with rfl | m
    · exact ⟨_,h⟩
    · exact ih m

theorem frames {src : Fin 336 → Source} {tile : Fin 336} {past : History}
    {bs : List Bytes} {d : Tile} (ok : fromBytes src tile past bs = some d) :
    ∃ panels, List.Forall₂ (fun b xs => cohort (src tile) b = some xs) bs panels ∧
      panels.flatten.length = 5115 ∧ table (src tile) panels.flatten = d ∧
      ∀ x ∈ panels.flatten, ready (src tile) x := by
  unfold fromBytes at ok
  obtain ⟨panels,read,test⟩ := Option.bind_eq_some_iff.mp ok
  obtain ⟨_,h,eq⟩ := Option.bind_eq_some_iff.mp test
  have paired := mapped read
  cases eq
  refine ⟨panels,paired,?_,rfl,?_⟩
  · by_contra hn
    simp [guard,-List.length_flatten,hn] at h
  intro x mem
  obtain ⟨group,present,inside⟩ := List.mem_flatten.mp mem
  obtain ⟨b,result⟩ := parent paired present
  exact (panel result).1 _ inside

open Finset PlaneBounds
open GroupEnvelope (Checked center boundAt radius)

def used (s : Source) : Finset (Index s.width) :=
  univ.filter (fun j => j.val < s.k)

theorem count (fits : s.k ≤ 2^s.width) : #(used s) = s.k := by
  refine Eq.trans ?_ (card_range s.k)
  apply card_bij (fun j _ => j.val)
  · exact fun _ h => mem_range.mpr (mem_filter.mp h).2
  · exact fun _ _ _ _ h => Fin.ext h
  · intro j h
    have small := mem_range.mp h
    exact ⟨⟨j,lt_of_lt_of_le small fits⟩,mem_filter.mpr ⟨mem_univ _,small⟩,rfl⟩

def norm (s : Source) (r : Reading) (a : Fin 8) : Norm :=
  let v := planes (pair s r) a
  ⟨univ.sup (fun i => (v i).natAbs), ∑ i, (v i).natAbs, ∑ i, (v i).natAbs^2⟩

theorem covers (s : Source) (r : Reading) (a : Fin 8) :
    Covers (norm s r a) (planes (pair s r) a) :=
  ⟨fun i => le_sup (f := fun i => (planes (pair s r) a i).natAbs) (mem_univ i),
    le_rfl,le_rfl⟩

def sums (r : Reading) (row : ℕ) (g : Start) :=
  PackingWire.claim r.packed row (GroupedPoint.offset g)

def grouping (s : Source) (r : Reading) (row : ℕ) := mask s r (rankOf s r row)

/-- The receiver's integer and endpoint checks on one decoded row. -/
structure Test (s : Source) (r : Reading) (j grid : ℕ) (q : Fin 8 → Norm) (u : ℕ) : Prop where
  magnitude : ∀ g, (sums r j g).natAbs ≤ boundAt (grouping s r j) (bound s.k q (norm s r)) g
  span : ∀ g, boundAt (grouping s r j) (bound s.k q (norm s r)) g +
      (sums r j g).natAbs ≤ 1073741823
  low : BinaryRounding.round (grid+r.grid) (center (sums r j) -
    radius (grouping s r j) (bound s.k q (norm s r))) = some u
  high : BinaryRounding.round (grid+r.grid) (center (sums r j) +
    radius (grouping s r j) (bound s.k q (norm s r))) = some u

theorem enclosure (mem : rows[ordinal p]? = some r) (ok : ready s r)
    (j : DecodedProjection.Row (table s rows)) (live : j.val < s.rows)
    (fits : s.k ≤ 2^s.width) (cap : s.k ≤ 16384)
    (w : Index s.width → Word) (grid u : ℕ) (q : Fin 8 → Norm)
    (left : Represents w grid (DecodedProjection.weight (table s rows) j))
    (cover : ∀ a, Covers (q a) (planes (DecodedProjection.weight (table s rows) j) a))
    (checked : Test s r j.val grid q u) :
    CausalEvaluation.Enclosed (table s rows) ⟨s.width,w,vector s r⟩ u := by
  have right : (table s rows).x ((table s rows).slot p) = pair s r := by
    change (rows[ordinal p]?.map (pair s)).getD _ = _
    rw [mem]
    rfl
  have schedule : DecodedProjection.schedule (table s rows) j p = grouping s r j.val :=
    assigned mem j
  have cells : DecodedProjection.claims (table s rows) j p = sums r j.val :=
    funext (reported mem j live)
  have sz : @Finset.card (Index (table s rows).width) (used s) = s.k := count fits
  refine .intro j p w (vector s r) grid r.grid (used s) q (norm s r) u left
    (activation mem ok) cover ?_ ?_ ?_ ?_ ?_ ?_
  · rw [right]
    exact covers s r
  · rw [right]
    intro i hi a
    apply padding s r i a
    change i ∉ (used s : Finset (Index s.width)) at hi
    exact le_of_not_gt (fun h => hi (mem_filter.mpr ⟨mem_univ _,h⟩))
  · rwa [sz]
  · rw [schedule,cells,sz]
    exact ⟨valid _ _ _,checked.magnitude,checked.span⟩
  · rw [schedule,cells,sz]
    exact checked.low
  · rw [schedule,cells,sz]
    exact checked.high

private theorem parsed {bs : List Bytes} {panels : List (List Reading)}
    (ok : List.Forall₂ (fun b xs => cohort s b = some xs) bs panels) :
    bs.mapM (cohort s) = some panels := by
  induction ok with
  | nil => simp
  | cons h _ ih => simp [List.mapM_cons,h,ih]

open CausalEvaluation

theorem receipt {src : Fin 336 → Source} {ids : IndexedParser.SourceId}
    {tile : Fin 336} {db past tape : History} {reqs : List JointInputs.Request}
    {prev : HashDependencies.Digest} {bs : List Bytes} {message : Handoff.Claim}
    {panels : List (List Reading)}
    (head : past ⊆ db) (follow : JointPrefix.check past = some (reqs,prev))
    (seen : List.Forall₂ (JointInputs.Attached db) reqs bs)
    (data : List.Forall₂ (fun b xs => cohort (src tile) b = some xs) bs panels)
    (total : panels.flatten.length = 5115)
    (prod : Product (table (src tile) panels.flatten) prev message)
    (sub : message.log ⊆ db)
    (opening : QueryFrames.Opening tape db (ids tile) message.initial message.digest message.seq)
    (mem : panels.flatten[ordinal p]? = some r)
    (j : DecodedProjection.Row (table (src tile) panels.flatten)) (live : j.val < (src tile).rows)
    (fits : (src tile).k ≤ 2^(src tile).width) (cap : (src tile).k ≤ 16384)
    (w : Index (src tile).width → Word) (grid u : ℕ) (q : Fin 8 → Norm)
    (left : Represents w grid (DecodedProjection.weight (table (src tile) panels.flatten) j))
    (cover : ∀ a, Covers (q a) (planes (DecodedProjection.weight (table (src tile) panels.flatten) j) a))
    (checked : Test (src tile) r j.val grid q u) :
    Receipt ids (fromBytes src) tape db ⟨(src tile).width,w,vector (src tile) r⟩ u := by
  have result : fromBytes src tile past bs = some (table (src tile) panels.flatten) := by
    simp [fromBytes,parsed data,guard,-List.length_flatten,total]
  have ok : ready (src tile) r := by
    obtain ⟨row,hr⟩ := List.getElem?_eq_some_iff.mp mem
    obtain ⟨g,present,inside⟩ := List.mem_flatten.mp (hr ▸ List.getElem_mem row :
      r ∈ panels.flatten)
    obtain ⟨_,result⟩ := parent data present
    exact (panel result).1 r inside
  refine ⟨_,⟨tile,past,reqs,prev,bs,message,head,follow,seen,result,prod,sub,opening⟩,?_⟩
  exact enclosure mem ok j live fits cap w grid u q left cover checked

end
end FrozenDecoder
