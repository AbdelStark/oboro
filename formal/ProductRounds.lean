import ProductEvents

/-! Advancing through the recorded pairs recovers the exact typed product
events, including every retry. The resulting digest and counter are
those at the start of the next unconsumed event. -/
namespace ProductRounds
open ChallengeFrames (digest)
open ChallengeReplay (fits log)
open FieldStream (Block Tape)
open ProductEvents (word polynomial)
open M31Tower (E16)
open JointInputs (History)
noncomputable section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

variable {l t : Tape} {prev last : Block} {n m : ℕ}

def pairs (ps : List (E16 × E16)) := ps.map fun (a,b) => (word a,word b)

theorem events (ps : List (E16 × E16)) (zs : List E16) (room : fits l)
    (ok : ProductStream.rounds (pairs ps) (zs.map word) prev n l = some (last,m,t)) :
    fits t ∧ ∃ used : History, log l = used ++ log t ∧ m = n + used.length ∧
      3 * ps.length ≤ used.length ∧
      OpeningWire.Events ps zs (digest prev) n used (digest last) m := by
  induction ps generalizing zs prev n l with
  | nil =>
    cases zs with
    | nil =>
      change some (prev,n,l) = some (last,m,t) at ok
      cases ok
      exact ⟨room,[],rfl,rfl,le_refl _,.done⟩
    | cons => contradiction
  | cons pair ps ih =>
    obtain ⟨p,q⟩ := pair
    cases zs with
    | nil => contradiction
    | cons z zs =>
      rw [pairs,List.map_cons,List.map_cons,ProductStream.rounds] at ok
      simp only [bind,Option.bind_eq_some_iff] at ok
      obtain ⟨⟨h,i,r⟩,a,⟨w,j,s⟩,b,⟨y,k,t'⟩,d,step⟩ := ok
      obtain ⟨_,rfl,rr,_,u,first,px⟩ := ProductEvents.absorbed room a
      obtain ⟨bound,rfl,rs,_,v,second,qx⟩ := ProductEvents.absorbed rr b
      obtain ⟨rt,front,e,ne,ctr,draw⟩ := ProductEvents.drawn .sumcheck rs d
      have nz := List.length_pos_of_ne_nil ne
      obtain ⟨done,later,logs,nxt,low,ev⟩ := ih zs rt step
      rw [ProductEvents.pair] at px qx
      rw [show WireOctets.view "indexed-coordinate".toUTF8 = ProductGrammar.label by decide +kernel] at draw
      refine ⟨done,(u,digest h)::(v,digest w)::(log front ++ later),?_,?_,?_,.step bound px qx draw ev⟩
      · rw [first,second,e,show log (front ++ t') = log front ++ log t' by simp [log],logs]
        simp only [List.cons_append,List.append_assoc]
      · dsimp only at ctr nxt
        simp only [List.length_cons,List.length_append,log,List.length_map]
        omega
      · simp only [List.length_cons,List.length_append,log,List.length_map]
        omega

theorem checked (p : OpeningWire.Payload) (z : E16) (zs : List E16) (room : fits l)
    (ok : ProductStream.check (polynomial p.q) (word z) (pairs p.pairs) (zs.map word)
      (word p.endValue) prev n l = some (last,m,t)) :
    fits t ∧ l.length+n = m+t.length ∧ n + 3*p.pairs.length + 3 ≤ m ∧
    ∃ (u : OracleAddress.Address) (h : Block) (point : Tape) (answer : Block) (j : ℕ)
      (trace : History) (final : Block) (k : ℕ) (a : OracleAddress.Address),
      log l = (u,digest h)::(log point ++ trace ++ (a,digest last)::log t) ∧
      n+1 < 2^64 ∧ u.val = (PointGrammar.message (digest prev) n p.q).wire ∧
      FieldDraw.consume OracleAddress.wire .sumcheck PointGrammar.label (digest h) (n+1)
        [] (log point) = some (z,digest answer,j,[]) ∧
      OpeningWire.Events p.pairs zs (digest answer) j trace (digest final) k ∧
      k+1 < 2^64 ∧ m = k+1 ∧ a.val = (TerminalGrammar.message (digest final) k p.endValue).wire := by
  simp only [ProductStream.check,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨⟨h,i,r⟩,a,⟨w,j,s⟩,b,⟨y,k,t'⟩,c,step⟩ := ok
  obtain ⟨start,rfl,rr,n₁,u,first,px⟩ := ProductEvents.absorbed room a
  obtain ⟨rs,front,e,ne,ctr,draw⟩ := ProductEvents.drawn .sumcheck rr b
  obtain ⟨rt,trace,run,nxt,low,ev⟩ := events p.pairs zs rs c
  obtain ⟨bound,rfl,rest,n₂,v,finish,vx⟩ := ProductEvents.absorbed rt step
  rw [ProductEvents.point] at px
  rw [ProductEvents.terminal] at vx
  rw [show WireOctets.view "indexed-point".toUTF8 = PointGrammar.label by decide +kernel] at draw
  have nz := List.length_pos_of_ne_nil ne
  have n₃ := congrArg List.length run
  simp only [log,List.length_map,List.length_append] at n₃
  dsimp only at n₁ n₂ ctr nxt
  rw [e,List.length_append] at n₁
  refine ⟨rest,by dsimp only;omega,by dsimp only;omega,u,h,front,w,j,trace,y,k,v,
    ?_,start,px,draw,ev,bound,rfl,vx⟩
  rw [first,e,show log (front ++ s) = log front ++ log s by simp [log],run,finish]
  simp only [List.append_assoc]

end
end ProductRounds
