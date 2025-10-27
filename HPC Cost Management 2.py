import pandas as pd
import numpy as np
import glob
import os
import re
from datetime import datetime
import calendar

'''Function that gets Resource2 ready for the merge with assignment'''
def standardize_resource_column(df, resource_col='Resource', target_col='Resource2'):
    df[target_col] = df[resource_col]

    def extract_aze_from_researchdata(v):
        v = str(v).lower()
        m = re.search(r'researchdata[-_]?(\d+)(?:[-_](\d+))?', v)
        if m:
            p1, p2 = m.group(1), m.group(2)
            return f"aze-cpu-{p1}-{p2}" if p2 else f"aze-cpu-{p1}"
        return v
    
    research_mask = df[resource_col].str.contains(r'researchdata', na=False, case=False)
    df.loc[research_mask, target_col] = df.loc[research_mask, resource_col].apply(extract_aze_from_researchdata)
    aze_mask = df[resource_col].str.contains(r'aze-cpu-\d+(?:-\d+)?', na=False)
    df.loc[aze_mask, target_col] = df.loc[aze_mask, resource_col].str.extract(r'(aze-cpu-\d+(?:-\d+)?)', expand=False)
    mask_simple_aze = df[target_col].str.match(r'^aze-cpu-\d+$', na=False)
    df.loc[mask_simple_aze, target_col] = df.loc[mask_simple_aze, target_col] + '-0'
    hpc_mask = df[resource_col].str.startswith('hpc', na=False)
    df.loc[hpc_mask, target_col] = 'hpc'
    aml_mask = df[resource_col].str.contains('aml', na=False)
    df.loc[aml_mask, target_col] = 'aml'
    return df

'''Function that once the merge is done looks for missing Classification values and adds the unassigned AVD '''
def enrich_classification_and_assignment(df, report_start_date=None):
    # Initialize Classification_NoOS column - this will preserve the classification without OS distinction
    df['Classification_NoOS'] = df.get('Classification', pd.Series(index=df.index, dtype='object'))
    
    # Create ServiceTier_cleaned for pattern matching
    df['ServiceTier_cleaned'] = (df['ServiceTier'].astype(str).str.replace('\u00a0', ' ', regex=False).str.replace(r'[-_]', ' ', regex=True).str.replace(r'\s+', ' ', regex=True).str.strip().str.lower())
    
    # Apply all classification logic to Classification_NoOS first (without Linux distinction)
    # HPC/Cyclecloud classification
    hpc_mask = (df['Classification_NoOS'].isna() & (df['Resource'].str.contains('hpc', case=False, na=False) | df['ResourceGroupName'].str.contains('hpc', case=False, na=False)))
    df.loc[hpc_mask, 'Classification_NoOS'] = 'HPC/Cyclecloud'
    
    hpc_mask2 = (df['Classification_NoOS'].isna() & (df['ResourceGroupName'].str.contains('cyclecloud', case=False, na=False)))
    df.loc[hpc_mask2, 'Classification_NoOS'] = 'HPC/Cyclecloud'
    
    hpc_mask_reagan = (df['Classification_NoOS'].isna() & (df['Resource'].str.contains('reagan', case=False, na=False)))
    df.loc[hpc_mask_reagan, 'Classification_NoOS'] = 'HPC/Cyclecloud'
    
    # AML classification
    aml_mask = (df['Classification_NoOS'].isna() & (df['Resource'].str.contains('aml', case=False, na=False) | df['ResourceGroupName'].str.contains('aml', case=False, na=False)))
    df.loc[aml_mask, 'Classification_NoOS'] = 'AML'
    
    # CISI classification
    cisi_mask = (df['Classification_NoOS'].isna() & (df['Resource'].str.contains('cisi', case=False, na=False) | df['ResourceGroupName'].str.contains('cisi', case=False, na=False)))
    df.loc[cisi_mask, 'Classification_NoOS'] = 'CISI'
    
    # Reservation order classification
    rorder_mask = (df['Classification_NoOS'].isna() & (df['ResourceType'].str.contains('Reservation order', case=False, na=False)))
    df.loc[rorder_mask, 'Classification_NoOS'] = 'AVD'
    
    # Fill remaining classifications
    df['Classification_NoOS'] = df['Classification_NoOS'].fillna('Other')
    
    # Now copy Classification_NoOS to Classification and then apply Linux distinction
    df['Classification'] = df['Classification_NoOS'].copy()
    
    # Handle Linux classification - override Classification but keep Classification_NoOS as original
    linux_mask = ((df['ServiceTier'].str.contains('linux', case=False, na=False)) | (df['ServiceTier_cleaned'].str.contains(r'\blinux\b', na=False))) & df['ServiceName'].str.contains('Virtual Machines', case=False, na=False)
    df.loc[linux_mask, 'Classification'] = 'Linux'
    
    # Unassigned Linux
    unassigned_linux_mask = (df['Classification'] == 'Linux') & df['Faculty'].isna()
    df.loc[unassigned_linux_mask, ['Faculty', 'Dept']] = 'Non Faculty Linux (CISI)'
    
    # Handle Date_ended filtering if report_start_date is provided
    if report_start_date is not None:
        df['Date_ended'] = pd.to_datetime(df['Date_ended'], errors='coerce')
        ended_before = df['Date_ended'].notna() & (df['Date_ended'] < report_start_date)
        df.loc[ended_before, ['Faculty', 'Dept']] = np.nan
    
    # Rahul-specific handling
    rahul_any = (df['Resource'].str.contains('rahul', case=False, na=False) | df['ResourceGroupName'].str.contains('rahul', case=False, na=False))
    df.loc[rahul_any, 'Classification'] = 'AVD'
    df.loc[rahul_any & df['Faculty'].isna(), 'Faculty'] = 'Rahul Divekar'
    
    # Unassigned AVD handling - assign to temporary category
    unassigned_avd_mask = (df['Classification'] == 'AVD') & (df['Faculty'].isna()) & (df['Dept'].isna())
    df.loc[unassigned_avd_mask, 'Faculty'] = 'Fixed Cost & Unassigned AVD'
    df.loc[unassigned_avd_mask, 'Dept'] = 'Fixed Cost & Unassigned AVD'
    
    # Cost and charge type setup
    df['CostUSD'] = pd.to_numeric(df['CostUSD'], errors='coerce')
    df['CostUSD'] = df['CostUSD'].astype(float)
    df['ChargeType'] = np.where((df['ServiceName'].str.contains('Virtual Machines', case=False, na=False)) & (~df['ResourceType'].str.contains('Reservation order', case=False, na=False)), 'Compute charge', 'Non Compute charge')
    
    # Split Fixed Cost & Unassigned AVD into Unassigned AVD (compute) and Fixed Cost (non-compute)
    define_ufc_mask = ((df['Faculty'] == 'Fixed Cost & Unassigned AVD') & (df['ChargeType'] == 'Compute charge'))
    df.loc[define_ufc_mask, 'Faculty'] = 'Unassigned AVD'
    df.loc[define_ufc_mask, 'Dept'] = 'Unassigned AVD'
    
    define_fc_mask = ((df['Faculty'] == 'Fixed Cost & Unassigned AVD') & (df['ChargeType'] == 'Non Compute charge'))
    df.loc[define_fc_mask, 'Faculty'] = 'Fixed Cost'
    df.loc[define_fc_mask, 'Dept'] = 'Fixed Cost'
    
    # Override Rahul faculty name
    df.loc[rahul_any, 'Faculty'] = 'Rahul Divekar'
    
    # ResourceType2 for better categorization
    df['ResourceType2'] = np.where(df['ResourceType'].isin(['Disk', 'Virtual machine']), df['ServiceName'], df['ResourceType'])
    
    return df

'''Set the current directory'''
current_dir = os.path.dirname(os.path.abspath(__file__))

'''Create dataframe'''
parent_dir = os.path.dirname(current_dir)
file_path = os.path.join(parent_dir, "Assignment Sheet HPC.xlsx")
# Read the assignment sheet with proper headers
assignment = pd.read_excel(file_path, sheet_name='Assignment')

# Debug: Print column names to see what we actually have
print("Actual column names in assignment sheet:")
print(assignment.columns.tolist())
print("\nFirst few rows:")
print(assignment.head())

# Rename columns to match our expected names
assignment = assignment.rename(columns={
    'HPC Machine': 'HPC_machine',
    'Date Assigned': 'Date_assigned', 
    'Date Ended': 'Date_ended'
})

# Ensure HPC_machine is treated as string and handle any potential data type issues
assignment['HPC_machine'] = assignment['HPC_machine'].astype(str)


'''Giving the column the same format for AZE, HPC, AML and BuyGames to help match with resources in the report'''
# Initialize HPC_machine2 column
assignment['HPC_machine2'] = assignment['HPC_machine']

# Handle AZE-CPU patterns (space version only)
aze_mask = assignment['HPC_machine'].str.startswith('AZE-CPU', na=False)
assignment.loc[aze_mask, 'HPC_machine2'] = assignment.loc[aze_mask, 'HPC_machine'].str.lower().str.replace(' ', '-', regex=False)

# Handle HPC patterns
hpc_mask = assignment['HPC_machine'].str.startswith('HPC', na=False)
assignment.loc[hpc_mask, 'HPC_machine2'] = 'hpc'

# Handle AML patterns
aml_mask = assignment['HPC_machine'].str.startswith('AML', na=False)
assignment.loc[aml_mask, 'HPC_machine2'] = 'aml'

# Handle specific CISI and BuyGame entries
assignment.loc[assignment['HPC_machine'] == 'CISI DB', 'HPC_machine2'] = 'cisi-db'
assignment.loc[assignment['HPC_machine'] == 'CISI Web', 'HPC_machine2'] = 'cisi-web'
assignment.loc[assignment['HPC_machine'] == 'CISI Web2', 'HPC_machine2'] = 'dev-cisi-web2'
assignment.loc[assignment['HPC_machine'] == 'BuyGame', 'HPC_machine2'] = 'buygame'

'''Give dataframe the value it needs for Classification'''
conditions = [assignment['Dept'] == 'CISI', assignment['HPC_machine'].str.startswith('AZE', na=False), assignment['HPC_machine'].str.startswith('HPC', na=False), assignment['HPC_machine'].str.startswith('AML', na=False), assignment['HPC_machine'].str.startswith('CISI', na=False), assignment['HPC_machine'].str.startswith('BuyGame', na=False), assignment['HPC_machine'].str.startswith('NAS CISI', na=False) ]
choices = ['CISI', 'AVD', 'HPC/Cyclecloud', 'AML', 'CISI', 'BuyGame', 'CISI']
assignment['Classification'] = np.select(conditions, choices, default='Other')

'''Create cutoff date for faculty to be taken into account for the visualization, this will be used to find the correct directory for the biweekly files'''
if datetime.today() < datetime(datetime.today().year, 7, 31):
    cutoff = datetime(datetime.today().year - 1, 7, 1)
else:
    cutoff = datetime(datetime.today().year, 7, 1)

today = datetime.today()
reporting_month = today.month - 1 or 12
reporting_year = today.year if today.month > 1 else today.year - 1
reporting_date = datetime(reporting_year, reporting_month, 1)
last_day = calendar.monthrange(reporting_date.year, reporting_date.month)[1]
fy_label = f"FY {cutoff.year + 1}"

'''Assign Research to the faculty based on the faculty name and start dates'''
file_path2 = os.path.join(parent_dir, "EmailsInfoCSV_utf8.csv")
research = pd.read_csv(file_path2, header=0)

# Debug: Print column names to see what we actually have in research CSV
print("\nActual column names in research CSV:")
print(research.columns.tolist())

assignment['Date_assigned'] = pd.to_datetime(assignment['Date_assigned'])
# Rename the columns to match our expected names
research = research.rename(columns={
    'Start Date': 'Start_date', 
    'End Date': 'End_date',
    'Research Name': 'Research_name',
    'ResearchClassification': 'Research_Class'
})
research['Start_date'] = pd.to_datetime(research['Start_date'])

ass_res = assignment.merge(research, left_on='Faculty', right_on='Name')
valid_matches_ar = ass_res[ass_res['Date_assigned'] > ass_res['Start_date']].copy()
valid_matches_ar['delta'] = (valid_matches_ar['Date_assigned'] - valid_matches_ar['Start_date']).dt.days
valid_matches_ar = valid_matches_ar.sort_values(['Faculty', 'delta'])
best_match = valid_matches_ar.drop_duplicates(subset='Faculty', keep='first')

# Check what columns are available in best_match
print("\nColumns available in best_match:")
print(best_match.columns.tolist())

# Use only the columns that actually exist
available_cols = ['Faculty']
if 'Research_name' in best_match.columns:
    available_cols.append('Research_name')
if 'Research_Class' in best_match.columns:
    available_cols.append('Research_Class')

assignment_with_research = assignment.merge(best_match[available_cols], on='Faculty', how='left')

# Only fill Research_name if the column exists
if 'Research_name' in assignment_with_research.columns:
    assignment_with_research['Research_name'] = assignment_with_research['Research_name'].fillna("Non specified Research")
else:
    assignment_with_research['Research_name'] = "Non specified Research"

# Only fill Research_Class if the column exists  
if 'Research_Class' in assignment_with_research.columns:
    assignment_with_research['Research_Class'] = assignment_with_research['Research_Class'].fillna("Non specified Research")
else:
    assignment_with_research['Research_Class'] = "Non specified Research"

assignment_with_research['Date_ended'] = assignment_with_research['Date_ended'].fillna(datetime.today())

'''Creating deduplicated assignment - sorted by most recent assignment first'''
assignment_sorted = assignment.sort_values(by='Date_assigned', ascending=False)
assignment_deduped = assignment_sorted.drop_duplicates(subset='HPC_machine2', keep='first')

'''Dealing with the reports, creating a Resource2 to make it easier to match with assignment'''
month_day_range = f"7-1 to {reporting_date.month}-{last_day}"
file_path_ry = os.path.join(current_dir, "AzureReports", "Yearly", fy_label, f"HPC Cost {month_day_range}.xlsx")
report = pd.read_excel(file_path_ry, sheet_name = 'Data')
report = standardize_resource_column(report)

'''Merging the Assignment with the Report for overview visuals'''
merged_overview = report.merge(assignment_deduped, how='left', left_on='Resource2', right_on='HPC_machine2')
merged_overview = enrich_classification_and_assignment(merged_overview)

merged_overview.to_csv('merged_overview.csv', index=False)


'''Load the Month excel'''
month_day_range_monthly = f"{reporting_date.month}-1 to {reporting_date.month}-{last_day}"
file_path_rm = os.path.join(current_dir, "AzureReports", "Monthly", fy_label, f"HPC Cost {month_day_range_monthly}.xlsx")
report_month = pd.read_excel(file_path_rm, sheet_name = 'Data')
report_month = standardize_resource_column(report_month)

'''Merging the Assignment with the Report for monthly overview visuals'''
merged_overview_month = report_month.merge(assignment_deduped, how='left', left_on='Resource2', right_on='HPC_machine2')
merged_overview_month = enrich_classification_and_assignment(merged_overview_month)

merged_overview_month.to_csv('merged_overview_month.csv', index=False)

'''Read the Biweekly reports'''
folder_path = rf"C:\Users\giuli\Documents\RA\Bentley Projects\Updated Cost Management\HPC Cost Dash\AzureReports\Biweekly\{fy_label}"
file_paths = glob.glob(os.path.join(folder_path, "HPC Cost *.xlsx"))


'''Will begin by defining a Function to get a date from the name of the files (I will be getting a date from every biweekly file, so it is worth it to define a function'''
def extract_dates_from_filename(filename, cutoff):
    match = re.search(r"HPC Cost (\d{1,2})-(\d{1,2}) to (\d{1,2})-(\d{1,2})", filename)
    if match:
        start_month, start_day, end_month, end_day = map(int, match.groups())

        tentative_start = datetime(cutoff.year, start_month, start_day)
        tentative_end = datetime(cutoff.year, end_month, end_day)


        if tentative_start < cutoff:
            year_start = cutoff.year + 1
        else:
            year_start = cutoff.year

        if tentative_end < cutoff:
            year_end = cutoff.year + 1
        else:
            year_end = cutoff.year

        start_date = datetime(year_start, start_month, start_day)
        end_date = datetime(year_end, end_month, end_day)

        return start_date, end_date
    return None, None

biwkly = []

for file_path in file_paths:
    file_name = os.path.basename(file_path)
    start_date, end_date = extract_dates_from_filename(file_name, cutoff)

    if start_date and end_date:
        df = pd.read_excel(file_path, sheet_name='Data')
        df['Start_Date'] = start_date
        df['End_Date'] = end_date
        biwkly.append(df)

combined_biwkly = pd.concat(biwkly, ignore_index=True)
combined_biwkly = standardize_resource_column(combined_biwkly)

'''Match the asssignment with research sheet with the biweekly reports'''
combined_biwkly['Start_Date'] = pd.to_datetime(combined_biwkly['Start_Date'])
combined_biwkly['End_Date'] = pd.to_datetime(combined_biwkly['End_Date'])
assignment_with_research['Date_assigned'] = pd.to_datetime(assignment_with_research['Date_assigned'])
assignment_with_research['Date_ended'] = pd.to_datetime(assignment_with_research['Date_ended'])

merged_vm = combined_biwkly.merge(assignment_with_research, how='left', left_on='Resource2', right_on='HPC_machine2', suffixes=('', '_assign'))
valid_vm_matches = merged_vm[(merged_vm['Start_Date'] >= merged_vm['Date_assigned']) & (merged_vm['End_Date'] <= merged_vm['Date_ended'])].copy()
valid_vm_matches.sort_values(['Resource2', 'Start_Date', 'Date_assigned'], inplace=True)
valid_vm_matches = valid_vm_matches.drop_duplicates(subset=['Resource2', 'Start_Date', 'End_Date'], keep='first')
columns_to_add = ['Resource2', 'Start_Date', 'End_Date', 'Faculty', 'Dept', 'Classification', 'Research_name', 'Research_Class', 'Date_assigned', 'Date_ended']
vms_final = combined_biwkly.merge(valid_vm_matches[columns_to_add], on=['Resource2', 'Start_Date', 'End_Date'], how='left')
vms_final['Duration'] = (vms_final['Date_ended'] - vms_final['Date_assigned']).dt.days
match_counts = (vms_final.groupby(['Resource2', 'Date_assigned', 'Date_ended']).size().reset_index(name='MatchCount'))
vms_final = vms_final.merge(match_counts, on=['Resource2', 'Date_assigned', 'Date_ended'], how='left')
vms_final['MonthYear'] = vms_final['Start_Date'].dt.strftime('%b %Y')
vms_final['MonthYearSort'] = vms_final['Start_Date'].dt.year * 100 + vms_final['Start_Date'].dt.month

'''Names for empty spaces in Vistual machines'''
vms_final = enrich_classification_and_assignment(vms_final)
vms_final['Research_name'] = vms_final['Research_name'].fillna("Non specified Research")
vms_final['Research_Class'] = vms_final['Research_Class'].fillna("Non specified Research")

'''Series meter to know which meter belong to costs and assign fixed costs to those meters'''
series_rows = vms_final[vms_final['ServiceTier'].str.contains('series', case=False, na=False)]
series_meter_map = (series_rows.sort_values('Meter').groupby(['Resource2', 'Start_Date'])['Meter'].first())
vms_final['Series_Meter'] = vms_final.set_index(['Resource2', 'Start_Date']).index.map(series_meter_map.to_dict())

vms_final.to_csv('final_biwkly_with_assignment.csv', index=False)

'''File for adding department to the research file'''
research_with_dept = research.merge(assignment[['Faculty', 'Dept']], left_on='Name', right_on='Faculty', how='left')


research_with_dept.loc[:, 'End_date'] = (research_with_dept['End_date'].astype(str).str.strip().str.lower().replace('unknown', np.nan))

research_with_dept.loc[:, 'End_date'] = pd.to_datetime(research_with_dept['End_date'], errors='coerce')
research_with_dept['End_date'] = research_with_dept['End_date'].astype('datetime64[ns]')

latest_end_date = research_with_dept['End_date'].max()
research_with_dept.loc[research_with_dept['End_date'].isna(), 'End_date'] = latest_end_date
research_with_dept['Duration'] = research_with_dept['End_date'] - research_with_dept['Start_date']
research_with_dept['Duration'] = research_with_dept['Duration'].dt.days
first_of_this_month = datetime.today().replace(day=1)
end_of_last_month = first_of_this_month - pd.Timedelta(days=1)
research_with_dept['End_date_gantt'] = research_with_dept['End_date'].apply(lambda x: min(x, end_of_last_month) if pd.notna(x) else x)
research_with_dept.to_csv('research_with_dept.csv', index=False)

'''Create dates table for PowerBi titles'''
fy_start_year = end_of_last_month.year if end_of_last_month.month >= 7 else end_of_last_month.year - 1
start_date = datetime(fy_start_year, 7, 1)

# Build candidates_max from your existing frames; keep it tolerant to missing cols/frames
candidates_max = [end_of_last_month]
try:
    if 'End_Date' in vms_final.columns:
        candidates_max.append(pd.to_datetime(vms_final['End_Date']).max())
except Exception:
    pass
try:
    if 'Date_ended' in assignment_with_research.columns:
        candidates_max.append(pd.to_datetime(assignment_with_research['Date_ended']).max())
except Exception:
    pass
try:
    if 'End_date' in research_with_dept.columns:
        candidates_max.append(pd.to_datetime(research_with_dept['End_date']).max())
except Exception:
    pass

# Drop NaT/None and take the MIN vs last full month to avoid pointing into a partial month
candidates_max = [d for d in candidates_max if pd.notna(d)]
end_date = min(candidates_max) if candidates_max else end_of_last_month

# Build daily table
dates = pd.date_range(start=start_date, end=end_date, freq='D')
cal = pd.DataFrame({"Date": dates})

cal["Year"]           = cal["Date"].dt.year
cal["Month"]          = cal["Date"].dt.month
cal["Month Name"]     = cal["Date"].dt.strftime("%B")
cal["Month-Year"]     = cal["Date"].dt.strftime("%b %Y")
cal["MonthYearSort"]  = cal["Year"]*100 + cal["Month"]
cal["StartOfMonth"]   = cal["Date"].values.astype("datetime64[M]")
cal["EndOfMonth"]     = cal["StartOfMonth"] + pd.offsets.MonthEnd(0)
cal["Quarter"]        = "Q" + cal["Date"].dt.quarter.astype(str)

# Fiscal labels: Jul–Jun, FY named by ending year (e.g., Oct 2025 -> FY 2026)
cal["FY"]     = cal.apply(lambda r: r["Year"] + 1 if r["Month"] >= 7 else r["Year"], axis=1)
fmon          = ((cal["Month"] - 7) % 12) + 1  # Jul=1 ... Jun=12
cal["FMonth"] = fmon
cal["FQ"]     = "Q" + (((fmon - 1) // 3) + 1).astype(str)

# Optional flags
cal["IsMonthStart"] = cal["Date"].dt.is_month_start
cal["IsMonthEnd"]   = cal["Date"].dt.is_month_end

cal.to_csv("dim_calendar.csv", index=False)

'''Create new Dataframe for machines table'''

df = vms_final[vms_final['Series_Meter'].notna()][['Series_Meter', 'Meter', 'Classification', 'Classification_NoOS', 'Faculty', 'ResourceType2', 'ChargeType', 'ResourceType', 'CostUSD']].copy()

df = df.dropna(subset=['Meter', 'Classification'])

df['Storage_Flag'] = df['ResourceType2'] == 'Storage'
df['Compute_Flag'] = df['ChargeType'] == 'Compute charge'
df['Reservation_Flag'] = df['ResourceType'] == 'Reservation order'
df['Other_NonCompute_Flag'] = (
    (df['ChargeType'] == 'Non Compute charge') &
    (df['ResourceType2'] != 'Storage') &
    (df['ResourceType'] != 'Reservation order')
)

group_cols = ['Series_Meter', 'Classification']
value_cols = [
    'Faculty', 'CostUSD',
    'Storage_Flag', 'Compute_Flag',
    'Reservation_Flag', 'Other_NonCompute_Flag',
    'Classification_NoOS'
]

meter_class_summary = df[group_cols + value_cols].groupby(
    group_cols,
    group_keys=False
).apply(
    lambda g: (
        lambda d: pd.Series({
            'Classification_NoOS': d['Classification_NoOS'].iloc[0],
            'Unique_Faculty': d['Faculty'].nunique(),
            'Storage_Cost': d.loc[d['Storage_Flag'], 'CostUSD'].sum(),
            'Compute_Cost': d.loc[d['Compute_Flag'], 'CostUSD'].sum(),
            'Reservation_Cost': d.loc[d['Reservation_Flag'], 'CostUSD'].sum(),
            'Other_NonCompute_Cost': d.loc[d['Other_NonCompute_Flag'], 'CostUSD'].sum(),
            'Total_Cost': (
                d.loc[d['Storage_Flag'], 'CostUSD'].sum() +
                d.loc[d['Compute_Flag'], 'CostUSD'].sum() +
                d.loc[d['Reservation_Flag'], 'CostUSD'].sum() +
                d.loc[d['Other_NonCompute_Flag'], 'CostUSD'].sum()
            )
        })
    )(g.drop(columns=['Series_Meter', 'Classification']))
).reset_index()
meter_class_summary.to_csv('meter_summary.csv', index=False)

print(assignment_with_research.columns)