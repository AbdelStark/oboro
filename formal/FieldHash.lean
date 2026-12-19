import QueryStream

/-! Generate complete field draws. The budget counts hash calls,
including retries that keep only part of a candidate block. -/
namespace FieldHash
open FieldStream (Block Tape frame words fill sample)
open QueryStream (Hash replay)
section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192

variable {hash : Hash} {domain label : ByteArray} {prev last : Block}
    {n k fuel : Nat} {pending value : ByteArray} {log tail : Tape}

def draw (hash : Hash) (domain label : ByteArray) :
    Nat → Block → Nat → ByteArray → Option FieldStream.Result
  | 0, _, _, _ => none
  | fuel+1, prev, n, pending =>
    let x := frame domain label prev n
    if n+1 < 2^64 ∧ x.size < 2^64 then
      let h := hash x
      let buf := fill pending (words h)
      if buf.size < 64 then do
        let (v,t,k,rest) ← draw hash domain label fuel h (n+1) buf
        return (v,t,k,(x,h)::rest)
      else some (buf,h,n+1,[(x,h)])
    else none

theorem generated (ok : draw hash domain label fuel prev n pending =
    some (value,last,k,log)) :
    0 < log.length ∧ log.length ≤ fuel ∧ n+log.length = k ∧ k < 2^64 ∧
    replay hash log = true ∧
    ∀ suffix, sample domain label prev n pending (log++suffix) =
      some (value,last,k,suffix) := by
  induction fuel generalizing prev n pending log with
  | zero => cases ok
  | succ fuel ih =>
    rw [draw] at ok
    dsimp only at ok
    split at ok
    · rename_i valid
      split at ok
      · rename_i more
        simp only [bind,Option.bind_eq_some_iff] at ok
        obtain ⟨⟨v,t,i,rest⟩,run,eq⟩ := ok
        cases eq
        obtain ⟨_,cap,steps,limit,seen,read⟩ := ih run
        dsimp only at steps
        refine ⟨by simp,by simpa using cap,by
          simp only [List.length_cons]
          omega,limit,?_,?_⟩
        · simpa [replay,valid.2] using seen
        · intro suffix
          simp only [List.cons_append,sample,valid.1,true_and,ite_true,more]
          exact read suffix
      · rename_i full
        cases ok
        refine ⟨by simp,by simp,by simp,valid.1,by simp [replay,valid.2],?_⟩
        intro suffix
        simp [sample,valid.1,full]
    · contradiction

theorem later (ok : sample domain label prev n pending log = some (value,last,k,tail)) :
    n < k := by
  induction log generalizing prev n pending with
  | nil => cases ok
  | cons a xs ih =>
    rcases a with ⟨x,h⟩
    rw [sample] at ok
    dsimp only at ok
    split at ok
    · split at ok
      · exact Nat.lt_trans (Nat.lt_succ_self n) (ih ok)
      · cases ok
        exact Nat.lt_succ_self n
    · contradiction

theorem recovered (ok : sample domain label prev n pending log = some (value,last,k,tail))
    (seen : replay hash log = true) (room : k ≤ n+fuel) :
    ∃ prefixLog, log = prefixLog ++ tail ∧
      draw hash domain label fuel prev n pending = some (value,last,k,prefixLog) := by
  induction log generalizing prev n pending fuel with
  | nil => cases ok
  | cons a xs ih =>
    rcases a with ⟨x,h⟩
    rw [sample] at ok
    split at ok
    · rename_i valid
      obtain ⟨step,rfl⟩ := valid
      have valid : (frame domain label prev n).size < 2^64 ∧
          h = hash (frame domain label prev n) ∧ replay hash xs = true := by
        simpa [replay,and_assoc] using seen
      obtain ⟨size,rfl,rest⟩ := valid
      dsimp only at ok
      split at ok
      · rename_i more
        have time := later ok
        cases fuel with
        | zero => omega
        | succ m =>
          obtain ⟨ps,eq,done⟩ := ih ok rest (fuel := m) (by omega)
          refine ⟨(frame domain label prev n,hash (frame domain label prev n))::ps,?_,?_⟩
          · rw [eq]
            rfl
          · simp [draw,step,size,more,done]
      · rename_i enough
        cases ok
        cases fuel with
        | zero => omega
        | succ m => exact ⟨[(_,_)],rfl,by simp [draw,step,size,enough]⟩
    · contradiction

end
end FieldHash
