//! Partition filters on floating point columns must treat `-0.0` and `0.0` as equal, the same
//! way row-level filters do (IEEE 754 equality). See delta-io/delta-rs#5078.

use std::sync::Arc;

use arrow_array::{Array, Float32Array, Float64Array, Int32Array, RecordBatch};
use arrow_schema::{DataType as ArrowDataType, Field, Schema as ArrowSchema};
use datafusion::prelude::SessionContext;
use deltalake_core::DeltaTable;
use deltalake_core::delta_datafusion::DeltaSessionContext;
use deltalake_core::kernel::{DataType, PrimitiveType, StructField};
use deltalake_core::protocol::SaveMode;
use deltalake_test::TestResult;

/// Writes two rows, each in its own partition: id 1 holds `zero` (either `-0.0` or `0.0`) and
/// id 2 holds `5.0`.
async fn table_with_zero_partition(float32: bool, zero: f64) -> TestResult<DeltaTable> {
    let (delta_type, arrow_type) = if float32 {
        (PrimitiveType::Float, ArrowDataType::Float32)
    } else {
        (PrimitiveType::Double, ArrowDataType::Float64)
    };
    let table = DeltaTable::new_in_memory()
        .create()
        .with_columns(vec![
            StructField::new(
                "id".to_string(),
                DataType::Primitive(PrimitiveType::Integer),
                false,
            ),
            StructField::new("d".to_string(), DataType::Primitive(delta_type), true),
        ])
        .with_partition_columns(["d"])
        .await?;

    let schema = Arc::new(ArrowSchema::new(vec![
        Field::new("id", ArrowDataType::Int32, false),
        Field::new("d", arrow_type, true),
    ]));
    let values: Arc<dyn Array> = if float32 {
        Arc::new(Float32Array::from(vec![zero as f32, 5.0]))
    } else {
        Arc::new(Float64Array::from(vec![zero, 5.0]))
    };
    let batch = RecordBatch::try_new(schema, vec![Arc::new(Int32Array::from(vec![1, 2])), values])?;

    Ok(table
        .write(vec![batch])
        .with_save_mode(SaveMode::Append)
        .await?)
}

async fn ids_where(table: &DeltaTable, predicate: &str) -> TestResult<Vec<i32>> {
    let ctx: SessionContext = DeltaSessionContext::default().into();
    table.update_datafusion_session(&ctx.state())?;
    ctx.register_table("t", table.table_provider().await?)?;
    let batches = ctx
        .sql(&format!("SELECT id FROM t WHERE {predicate}"))
        .await?
        .collect()
        .await?;

    let mut ids = Vec::new();
    for batch in batches {
        let column = batch
            .column_by_name("id")
            .expect("id column")
            .as_any()
            .downcast_ref::<Int32Array>()
            .expect("id is Int32")
            .clone();
        ids.extend(column.iter().flatten());
    }
    ids.sort_unstable();
    Ok(ids)
}

/// Each case is checked against the IEEE 754 answer, where `-0.0 == 0.0`, so the expected rows
/// are the same whichever zero the partition holds and whichever zero the literal uses.
const CASES: &[(&str, &[i32])] = &[
    ("d = 0.0", &[1]),
    ("d = -0.0", &[1]),
    ("0.0 = d", &[1]),
    ("d <> 0.0", &[2]),
    ("d <> -0.0", &[2]),
    ("d >= 0.0", &[1, 2]),
    ("d >= -0.0", &[1, 2]),
    ("0.0 <= d", &[1, 2]),
    ("d > 0.0", &[2]),
    ("d > -0.0", &[2]),
    ("-0.0 < d", &[2]),
    ("d < 0.0", &[]),
    ("d < -0.0", &[]),
    ("d <= 0.0", &[1]),
    ("d <= -0.0", &[1]),
    ("d IN (0.0, 7.0)", &[1]),
    ("d IN (-0.0)", &[1]),
    ("d NOT IN (0.0)", &[2]),
    ("d IS NOT DISTINCT FROM 0.0", &[1]),
    ("d IS DISTINCT FROM -0.0", &[2]),
    ("d = 0.0 OR d = 5.0", &[1, 2]),
];

async fn check_all_cases(float32: bool) -> TestResult {
    let mut failures = Vec::new();
    for zero in [-0.0, 0.0] {
        let table = table_with_zero_partition(float32, zero).await?;
        for (predicate, expected) in CASES {
            let actual = ids_where(&table, predicate).await?;
            if actual != *expected {
                failures.push(format!(
                    "partition {zero:?}, {predicate}: expected {expected:?}, got {actual:?}"
                ));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "wrong rows for:\n{}",
        failures.join("\n")
    );
    Ok(())
}

#[tokio::test]
async fn test_double_partition_filters_treat_signed_zeros_as_equal() -> TestResult {
    check_all_cases(false).await
}

#[tokio::test]
async fn test_float_partition_filters_treat_signed_zeros_as_equal() -> TestResult {
    check_all_cases(true).await
}

#[tokio::test]
async fn test_delete_on_zero_removes_the_negative_zero_partition() -> TestResult {
    let table = table_with_zero_partition(false, -0.0).await?;
    let (table, metrics) = table.delete().with_predicate("d = 0.0").await?;
    assert_eq!(metrics.num_removed_files, 1);
    assert_eq!(ids_where(&table, "true").await?, vec![2]);
    Ok(())
}
