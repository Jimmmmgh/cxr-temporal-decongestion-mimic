with image_rows as (
    select
        m.subject_id,
        m.study_id,
        m.dicom_id,
        to_timestamp(
            (to_jsonb(m)->>'StudyDate') ||
            lpad(left(split_part(to_jsonb(m)->>'StudyTime', '.', 1), 6), 6, '0'),
            'YYYYMMDDHH24MISS'
        )::timestamp as cxr_time,
        to_jsonb(m)->>'ViewPosition' as view_position,
        row_number() over (
            partition by m.study_id
            order by
                case to_jsonb(m)->>'ViewPosition' when 'AP' then 1 when 'PA' then 2 else 9 end,
                m.dicom_id
        ) as image_rank
    from mimiciv_cxr.metadata m
    where to_jsonb(m)->>'ViewPosition' in ('AP', 'PA')
),
studies as (
    select
        x.subject_id,
        x.study_id,
        x.dicom_id,
        x.cxr_time,
        x.view_position,
        nullif(to_jsonb(c)->>'Edema', '')::numeric as edema,
        nullif(to_jsonb(c)->>'Pleural Effusion', '')::numeric as pleural_effusion,
        nullif(to_jsonb(c)->>'Support Devices', '')::numeric as support_devices
    from image_rows x
    join mimiciv_cxr.chexpert c using (subject_id, study_id)
    where x.image_rank = 1
),
icu_studies as (
    select
        s.*,
        i.hadm_id,
        i.stay_id,
        i.intime,
        i.outtime,
        i.first_careunit,
        i.last_careunit
    from studies s
    join mimiciv_icu.icustays i
      on i.subject_id = s.subject_id
     and s.cxr_time between i.intime and i.outtime
),
consecutive as (
    select
        x.*,
        lead(study_id) over (partition by stay_id order by cxr_time, study_id) as followup_study_id,
        lead(dicom_id) over (partition by stay_id order by cxr_time, study_id) as followup_dicom_id,
        lead(cxr_time) over (partition by stay_id order by cxr_time, study_id) as followup_cxr_time,
        lead(view_position) over (partition by stay_id order by cxr_time, study_id) as followup_view_position,
        lead(edema) over (partition by stay_id order by cxr_time, study_id) as followup_edema,
        lead(pleural_effusion) over (partition by stay_id order by cxr_time, study_id) as followup_pleural_effusion,
        lead(support_devices) over (partition by stay_id order by cxr_time, study_id) as followup_support_devices
    from icu_studies x
),
eligible_pairs as materialized (
    select
        *,
        extract(epoch from (followup_cxr_time - cxr_time)) / 3600.0 as interval_hours
    from consecutive
    where followup_cxr_time between cxr_time + interval '6 hours' and cxr_time + interval '168 hours'
      and (edema = 1 or pleural_effusion = 1)
),
loop_events as materialized (
    select
        stay_id,
        starttime,
        itemid,
        amount,
        amountuom,
        case
            when itemid = 229639 then amount * 40.0
            when itemid in (221794, 228340) then amount
        end as furosemide_equivalent_mg
    from mimiciv_icu.inputevents
    where itemid in (221794, 228340, 229639)
      and statusdescription = 'FinishedRunning'
      and amount > 0
      and amountuom = 'mg'
),
treated_pairs as materialized (
    select
        e.*,
        min(l.starttime) as first_loop_time,
        sum(l.furosemide_equivalent_mg) as loop_equivalent_between_cxrs,
        count(*) as loop_event_count
    from eligible_pairs e
    join loop_events l
      on l.stay_id = e.stay_id
     and l.starttime > e.cxr_time
     and l.starttime <= e.followup_cxr_time
     and l.furosemide_equivalent_mg between 1 and 2000
    group by
        e.subject_id, e.study_id, e.dicom_id, e.cxr_time, e.view_position,
        e.edema, e.pleural_effusion, e.support_devices, e.hadm_id, e.stay_id,
        e.intime, e.outtime, e.first_careunit, e.last_careunit,
        e.followup_study_id, e.followup_dicom_id, e.followup_cxr_time,
        e.followup_view_position, e.followup_edema, e.followup_pleural_effusion,
        e.followup_support_devices, e.interval_hours
),
ranked_pairs as (
    select
        t.*,
        row_number() over (partition by stay_id order by cxr_time, study_id) as pair_rank
    from treated_pairs t
)
select
    r.*,
    p.gender,
    p.anchor_year_group,
    p.anchor_age + extract(year from r.intime)::integer - p.anchor_year as age,
    a.race,
    a.hospital_expire_flag,
    a.dischtime
from ranked_pairs r
join mimiciv_hosp.patients p using (subject_id)
join mimiciv_hosp.admissions a using (subject_id, hadm_id)
where p.anchor_age + extract(year from r.intime)::integer - p.anchor_year >= 18
order by r.subject_id, r.stay_id, r.cxr_time;
