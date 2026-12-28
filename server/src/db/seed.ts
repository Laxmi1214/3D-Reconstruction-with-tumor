import 'dotenv/config';
import bcrypt from 'bcryptjs';
import { db, queryClient } from './index.js';
import { users, type NewUser } from './schema.js';

/**
 * Sample accounts for local testing / demo:
 *   5 Radiologists, 5 Doctors, 5 Patients.
 * Default password for ALL seeded sample accounts: Demo@1234
 */
const DEFAULT_SEED_PASSWORD = process.env.SEED_DEFAULT_PASSWORD || 'Demo@1234';

const SAMPLE_ACCOUNTS: Array<Pick<NewUser, 'name' | 'email' | 'role'>> = [
  // 5 Radiologists
  { name: 'Dr. Ananya Rao (Radiologist)', email: 'radiologist1@demo.com', role: 'radiologist' },
  { name: 'Dr. Karthik Nair (Radiologist)', email: 'radiologist2@demo.com', role: 'radiologist' },
  { name: 'Dr. Meera Iyer (Radiologist)', email: 'radiologist3@demo.com', role: 'radiologist' },
  { name: 'Dr. Vikram Menon (Radiologist)', email: 'radiologist4@demo.com', role: 'radiologist' },
  { name: 'Dr. Priya Sharma (Radiologist)', email: 'radiologist5@demo.com', role: 'radiologist' },

  // 5 Doctors
  { name: 'Dr. Arjun Kumar (Ortho)', email: 'doctor1@demo.com', role: 'doctor' },
  { name: 'Dr. Divya Sundar (Ortho)', email: 'doctor2@demo.com', role: 'doctor' },
  { name: 'Dr. Rohan Verma (Ortho)', email: 'doctor3@demo.com', role: 'doctor' },
  { name: 'Dr. Sneha Patel (Ortho)', email: 'doctor4@demo.com', role: 'doctor' },
  { name: 'Dr. Siddharth Das (Ortho)', email: 'doctor5@demo.com', role: 'doctor' },

  // 5 Patients
  { name: 'Arun Prakash', email: 'patient1@demo.com', role: 'patient' },
  { name: 'Kavya Ramesh', email: 'patient2@demo.com', role: 'patient' },
  { name: 'Suresh Babu', email: 'patient3@demo.com', role: 'patient' },
  { name: 'Nithya Selvam', email: 'patient4@demo.com', role: 'patient' },
  { name: 'Deepak Raj', email: 'patient5@demo.com', role: 'patient' },
];

async function seed() {
  console.log('Hashing default password for 15 sample users...');
  const passwordHash = await bcrypt.hash(DEFAULT_SEED_PASSWORD, 10);

  const values: NewUser[] = SAMPLE_ACCOUNTS.map((acc) => ({
    name: acc.name,
    email: acc.email.toLowerCase(),
    passwordHash,
    role: acc.role,
  }));

  const inserted = await db
    .insert(users)
    .values(values)
    .onConflictDoNothing({ target: users.email })
    .returning({ email: users.email, role: users.role });

  console.log(`Seed complete! Inserted ${inserted.length} new user(s) (${SAMPLE_ACCOUNTS.length - inserted.length} already existed).`);
  console.log(`Default password for seeded accounts: ${DEFAULT_SEED_PASSWORD}`);
}

seed()
  .catch((err) => {
    console.error('Seed failed:', err);
    process.exitCode = 1;
  })
  .finally(async () => {
    await queryClient.end();
  });
