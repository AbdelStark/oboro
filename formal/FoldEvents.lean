import FoldReads

/-! All ordered batch scalars and the four triples and their row challenges
come from the byte events between the symbol hash and the next root. -/
namespace FoldEvents
open FieldStream (put store Block Tape)
open ChallengeFrames (digest)
open ChallengeReplay (fits log)
open JointInputs (History)
open ProductEvents (word)
open M31Tower (E16)
open PcsRows (Words)
open SuffixWire (Scalars Events)
open WireOctets (view)
noncomputable section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

variable {l t : Tape} {h last : Block} {n i m k : ℕ}

theorem ordered (m : ℕ) :
    (List.finRange m).map Fin.val = List.range' 0 (List.finRange m).length := by
  apply List.ext_getElem
  · simp
  · intro j a b
    simp

def weights (v : Fin m → E16) (is : List (Fin m)) := is.map fun i => word (v i)

theorem scalars (v : Fin m → E16) (is : List (Fin m))
    (index : is.map Fin.val = List.range' i is.length) (room : fits l)
    (ok : FoldStream.batch (weights v is) i h n l = some (last,k,t)) :
    fits t ∧ ∃ used : History, log l = used ++ log t ∧ k = n + used.length ∧
      is.length ≤ used.length ∧ Scalars v is (digest h) n used (digest last) k := by
  induction is generalizing i h n l with
  | nil =>
    change some (h,n,l) = some (last,k,t) at ok
    cases ok
    exact ⟨room,[],rfl,rfl,le_refl _,.done⟩
  | cons j todo ih =>
    rw [List.map_cons,List.length_cons,List.range'_succ,List.cons.injEq] at index
    obtain ⟨rfl,more⟩ := index
    rw [weights,List.map_cons,FoldStream.batch] at ok
    simp only [bind,Option.bind_eq_some_iff] at ok
    obtain ⟨⟨b,q,r⟩,draw,step⟩ := ok
    obtain ⟨rr,front,eq,nz,counter,got⟩ := ProductEvents.drawn .batch room draw
    have := List.length_pos_of_ne_nil nz
    obtain ⟨done,later,logs,nxt,low,ev⟩ := ih more rr step
    rw [ChallengeFrames.uint] at got
    refine ⟨done,log front ++ later,?_,?_,?_,.step got ev⟩
    · rw [eq,show log (front ++ r) = log front ++ log r by simp [log],logs,List.append_assoc]
    · dsimp only at counter nxt
      simp only [List.length_append,log,List.length_map]
      omega
    · simp only [List.length_cons,List.length_append,log,List.length_map]
      omega

def values (w : Words) := store ((List.ofFn w).flatMap FieldDraw.encode)

theorem label (i : ℕ) : view (put 4 i) = JointInputs.u32 i := WireOctets.stored 4 i

theorem triple (h : Block) (n i : ℕ) (w : Words) :
    view (ProductStream.data "pcs-interlevel-round".toUTF8 (put 4 i) (values w) h n) =
      (PcsRows.event (digest h) n i w).wire := by
  rw [ProductStream.data,IndexEvents.frame,values,ProductEvents.words,label,
    show view "pcs-interlevel-round".toUTF8 =
      ExpansionMasks.octets ("pcs-interlevel-round".toList.map Char.toNat) by decide +kernel]
  rfl

def rows (ws : List Words) (zs : List E16) :=
  List.zipWith (fun w z => (values w,word z)) ws zs

theorem events (ws : List Words) (zs : List E16)
    (len : ws.length = zs.length) (room : fits l)
    (ok : FoldStream.rounds (rows ws zs) i h n l = some (last,k,t)) :
    fits t ∧ ∃ used : History, log l = used ++ log t ∧ k = n + used.length ∧
      2 * ws.length ≤ used.length ∧ Events i ws zs (digest h) n used (digest last) k := by
  induction ws generalizing zs i h n l with
  | nil =>
    cases zs with
    | nil =>
      change some (h,n,l) = some (last,k,t) at ok
      cases ok
      exact ⟨room,[],rfl,rfl,le_refl _,.done⟩
    | cons => contradiction
  | cons w todo ih =>
    cases zs with
    | nil => contradiction
    | cons z zs =>
      rw [rows,List.zipWith_cons_cons,FoldStream.rounds] at ok
      simp only [bind,Option.bind_eq_some_iff] at ok
      obtain ⟨⟨a,j,s⟩,data,⟨b,q,r⟩,draw,step⟩ := ok
      obtain ⟨bound,rfl,rs,_,x,first,px⟩ := ProductEvents.absorbed room data
      obtain ⟨rr,front,eq,nz,counter,got⟩ := ProductEvents.drawn .reduce rs draw
      have := List.length_pos_of_ne_nil nz
      obtain ⟨done,later,logs,nxt,low,ev⟩ := ih zs (Nat.succ.inj len) rr step
      rw [triple] at px
      rw [label] at got
      refine ⟨done,(x,digest a)::(log front ++ later),?_,?_,?_,.step bound px got ev⟩
      · rw [first,eq,show log (front ++ r) = log front ++ log r by simp [log],logs]
        simp only [List.cons_append,List.append_assoc]
      · dsimp only at counter nxt
        simp only [List.length_cons,List.length_append,log,List.length_map]
        omega
      · simp only [List.length_cons,List.length_append,log,List.length_map]
        omega

end
end FoldEvents
