import ProjectionRead

/-! No caller-supplied activation words or tile order. A group
visits the eight stripes in turn, then advances the KV state. -/
namespace ProjectionOrder
open ArchiveSession (Program)
open ArchiveTape (Session)
open ProjectionRead (Request)
open FrozenDecoder (Source Reading ordinal word)
open PositionOrder (position width)
open JointInputs (History)
open DecoderObserved (Scan)
open Bf16Grid (Word)
open QueryStream (Hash)
noncomputable section
set_option maxHeartbeats 1300000
set_option maxRecDepth 8192
set_option exponentiation.threshold 800

structure Address where
  group : Fin 32
  index : Fin (width group)
  tile : Fin 336

def stripe (t : Fin 336) : Fin 8 := ⟨min 7 (t.val/40),by omega⟩
def count (j : Fin 8) := if j.val = 7 then 56 else 40

def atTile (j : Fin 8) (k : Fin (count j)) : Fin 336 :=
  ⟨40*j.val+k.val, by
    have := k.isLt
    unfold count at this
    split at this <;> omega⟩

theorem owner (j : Fin 8) (k : Fin (count j)) : stripe (atTile j k) = j := by
  apply Fin.ext
  change min 7 ((40*j.val+k.val)/40) = j.val
  have := k.isLt
  unfold count at this
  split at this <;> omega

theorem covered (t : Fin 336) : ∃ k, atTile (stripe t) k = t := by
  have h : t.val-40*(stripe t).val < count (stripe t) := by
    unfold count stripe
    dsimp
    split <;> omega
  refine ⟨⟨_,h⟩, Fin.ext ?_⟩
  change 40*(stripe t).val+(t.val-40*(stripe t).val) = t.val
  simp only [stripe]
  omega

def line (g : Fin 32) (j : Fin 8) (p : Fin (width g)) :=
  (List.finRange (count j)).map fun k => Address.mk g p (atTile j k)

def part (g : Fin 32) (j : Fin 8) :=
  (List.finRange (width g)).flatMap (line g j)

def group (g : Fin 32) := (List.finRange 8).flatMap (part g)
def schedule := (List.finRange 32).flatMap group

theorem complete (x : Address) : x ∈ schedule := by
  obtain ⟨g,i,t⟩ := x
  obtain ⟨k,e⟩ := covered t
  exact List.mem_flatMap.mpr ⟨g,List.mem_finRange _,List.mem_flatMap.mpr
    ⟨stripe t,List.mem_finRange _,List.mem_flatMap.mpr ⟨i,List.mem_finRange _,
      List.mem_map.mpr ⟨k,List.mem_finRange _,by rw [e]⟩⟩⟩⟩

private theorem pieces {n : ℕ} (f : Fin n → List Address)
    (each : ∀ i, (f i).Nodup)
    (apart : ∀ i j x, x ∈ f i → x ∈ f j → i = j) :
    ((List.finRange n).flatMap f).Nodup := by
  refine List.nodup_flatMap.mpr ⟨fun i _ => each i,?_⟩
  have ns : List.Pairwise (· ≠ ·) (List.finRange n) := List.nodup_finRange n
  exact ns.imp fun {i j} e => List.disjoint_left.mpr fun {x} p q => e (apart i j x p q)

theorem lineAt {g : Fin 32} {j : Fin 8} {p : Fin (width g)} {x : Address}
    (mem : x ∈ line g j p) :
    x.group = g ∧ x.index.val = p.val ∧ stripe x.tile = j := by
  obtain ⟨k,_,rfl⟩ := List.mem_map.mp mem
  exact ⟨rfl,rfl,owner _ k⟩

theorem partAt {g : Fin 32} {j : Fin 8} {x : Address}
    (mem : x ∈ part g j) : x.group = g ∧ stripe x.tile = j := by
  obtain ⟨_,_,p⟩ := List.mem_flatMap.mp mem
  exact ⟨(lineAt p).1,(lineAt p).2.2⟩

theorem groupAt {g : Fin 32} {x : Address} (mem : x ∈ group g) : x.group = g := by
  obtain ⟨_,_,p⟩ := List.mem_flatMap.mp mem
  exact (partAt p).1

theorem unique : schedule.Nodup := by
  refine pieces group (fun g => ?_) (fun _ _ _ a b => (groupAt a).symm.trans (groupAt b))
  refine pieces (part g) (fun j => ?_)
    (fun _ _ _ a b => (partAt a).2.symm.trans (partAt b).2)
  refine pieces (line g j) (fun i => ?_)
    (fun _ _ _ a b => Fin.ext ((lineAt a).2.1.symm.trans (lineAt b).2.1))
  refine List.Nodup.map ?_ (List.nodup_finRange _)
  intro k m h
  have e := congrArg (fun x => x.tile.val) h
  change 40*j.val+k.val = 40*j.val+m.val at e
  exact Fin.ext (Nat.add_left_cancel e)

theorem size : schedule.length = 343728 := by
  have len (g : Fin 32) (j : Fin 8) :
      (part g j).length = width g * count j := by
    simp [part,line,List.length_flatMap,List.map_const',List.sum_replicate]
  have glen (g : Fin 32) : (group g).length = width g * 336 := by
    rw [group,List.length_flatMap]
    simp_rw [len]
    by_cases h : g.val = 31
    · simp only [width,h,↓reduceIte]; decide
    · simp only [width,h,↓reduceIte]; decide
  rw [schedule,List.length_flatMap]
  simp_rw [glen]
  decide

variable {src : Fin 336 → Source} {db : History} {s : Session src db} {b : Fin 5}
    {x : Address} {r : Reading} {xs : List Word}

def unpack (r : Reading) : List Word :=
  List.ofFn fun i : Fin (r.input.val.length / 16) => word r i.val

theorem decoded (ok : r.input.val = JointFields.rowBits xs) :
    unpack r = xs := by
  have n : r.input.val.length / 16 = xs.length := by
    rw [ok,JointFields.rowSize]
    omega
  unfold unpack
  rw [List.ofFn_congr n]
  conv => rhs; rw [← List.ofFn_get xs]
  exact congrArg List.ofFn (funext fun i => JointFields.input xs ok i)

def reading (s : Session src db) (b : Fin 5) (x : Address) :=
  (s.panels x.tile)[ordinal (position b x.group x.index)]?

def request (s : Session src db) (b : Fin 5) (x : Address) : Option Request := do
  let v ← reading s b x
  let a := unpack v
  if v.input.val = JointFields.rowBits a then
    some ⟨x.tile,x.group,x.index,a⟩
  else none

theorem recovered (ok : reading s b x = some r)
    (bytes : r.input.val = JointFields.rowBits xs) :
    request s b x = some ⟨x.tile,x.group,x.index,xs⟩ := by
  simp only [request,ok,bind,Option.bind,decoded bytes,ite_eq_left bytes]

theorem fixed {a : Request} (ok : request s b x = some a) :
    ∃ r, reading s b x = some r ∧ r.input.val = JointFields.rowBits a.input ∧
      a = ⟨x.tile,x.group,x.index,unpack r⟩ := by
  simp only [request,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨v,h,pass⟩ := ok
  split at pass
  · rename_i agrees
    cases pass
    exact ⟨v,h,agrees,rfl⟩
  · contradiction

variable {R H : Type} {n : ℕ} {pg : Program s n R H} {hash : Hash}
    {members : List ByteArray} {out : Scan R H}

def scan (p : Program s n R H) (hash : Hash) (b : Fin 5) (members : List ByteArray) :
    Option (Scan R H) := do
  let plan ← schedule.mapM (request s b)
  ProjectionRead.scan p hash b members plan

theorem resolved (ok : scan pg hash b members = some out) :
    ∃ plan, schedule.mapM (request s b) = some plan ∧ plan.length = 343728 ∧
      ProjectionRead.scan pg hash b members plan = some out := by
  simp only [scan,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨plan,ready,accept⟩ := ok
  have len := (List.forall₂_iff_get.mp (RotaryWords.mapped ready)).1
  exact ⟨plan,ready,len.symm.trans size,accept⟩

end
end ProjectionOrder
