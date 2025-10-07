from rest_framework import viewsets, permissions, status
from rest_framework.decorators import action
from rest_framework.response import Response
from .models import Skill, FreelancerProfile, ClientProfile, JobPost, Proposal
from .serializers import (
    SkillSerializer, FreelancerProfileSerializer, ClientProfileSerializer,
    JobPostSerializer, ProposalSerializer
)

class SkillViewSet(viewsets.ModelViewSet):
    queryset = Skill.objects.all()
    serializer_class = SkillSerializer
    permission_classes = [permissions.IsAuthenticatedOrReadOnly]

class FreelancerProfileViewSet(viewsets.ModelViewSet):
    queryset = FreelancerProfile.objects.all()
    serializer_class = FreelancerProfileSerializer
    permission_classes = [permissions.IsAuthenticated]

    def get_queryset(self):
        return FreelancerProfile.objects.filter(user=self.request.user)
    def create(self, request, *args, **kwargs):
        print("POST request received in FreelancerProfileViewSet")

        data = request.data.copy()
        skills_data = data.pop('skills', [])

        serializer = self.get_serializer(data=data)
        serializer.is_valid(raise_exception=True)

        # Save profile without skills first
        profile = serializer.save(user=request.user)

        # Handle ManyToMany skills
        for skill_item in skills_data:
            # If skills are strings
            if isinstance(skill_item, str):
                skill_name = skill_item.lower()
            # If skills are dicts (e.g., {"name": "Python"})
            elif isinstance(skill_item, dict):
                skill_name = skill_item.get('name', '').lower()
            else:
                continue

            if skill_name:
                skill_obj, _ = Skill.objects.get_or_create(name=skill_name)
                profile.skills.add(skill_obj)

        response_serializer = self.get_serializer(profile)
        return Response(response_serializer.data, status=status.HTTP_201_CREATED)

class ClientProfileViewSet(viewsets.ModelViewSet):
    queryset = ClientProfile.objects.all()
    serializer_class = ClientProfileSerializer
    permission_classes = [permissions.IsAuthenticated]

    def get_queryset(self):
        return ClientProfile.objects.filter(user=self.request.user)

class JobPostViewSet(viewsets.ModelViewSet):
    queryset = JobPost.objects.all()
    serializer_class = JobPostSerializer
    permission_classes = [permissions.IsAuthenticatedOrReadOnly]

    def perform_create(self, serializer):
        client_profile = ClientProfile.objects.get(user=self.request.user)
        serializer.save(client=client_profile)

    @action(detail=True, methods=['post'])
    def generate_ai_criteria(self, request, pk=None):
        """
        Generate AI-powered criteria suggestions for a job posting.
        This endpoint analyzes the job description and suggests relevant skills,
        experience requirements, and other criteria.
        """
        job = self.get_object()
        
        try:
            from .ai.job_matching import generate_job_criteria, store_job_embedding
            
            # Generate AI criteria
            ai_criteria = generate_job_criteria(job.description)
            
            # Store job in vector database for matching
            store_job_embedding(
                job_id=job.id,
                title=job.title,
                description=job.description
            )
            
            # Update job with AI suggestions
            job.ai_generated_criteria = ai_criteria
            job.save()
            
            return Response(ai_criteria, status=status.HTTP_200_OK)
            
        except Exception as e:
            return Response(
                {'error': f'Error generating AI criteria: {str(e)}'},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )

class ProposalViewSet(viewsets.ModelViewSet):
    queryset = Proposal.objects.all()
    serializer_class = ProposalSerializer
    permission_classes = [permissions.IsAuthenticated]

    def get_queryset(self):
        user = self.request.user
        if hasattr(user, 'freelancerprofile'):
            return Proposal.objects.filter(freelancer=user.freelancerprofile)
        elif hasattr(user, 'clientprofile'):
            return Proposal.objects.filter(job__client=user.clientprofile)
        return Proposal.objects.none()

    @action(detail=True, methods=['post'])
    def generate_ai_suggestion(self, request, pk=None):
        """
        Generate AI-powered suggestions for a proposal.
        Analyzes the match between the freelancer's profile and the job requirements.
        """
        proposal = self.get_object()
        
        try:
            from .ai.job_matching import find_matching_jobs
            
            # Get freelancer's skills and experience
            freelancer_profile = proposal.freelancer
            skills = [skill.name for skill in freelancer_profile.skills.all()]
            experience = freelancer_profile.experience_years
            
            # Find matching score
            matches = find_matching_jobs(
                freelancer_skills=skills,
                experience_years=experience,
                n_results=1
            )
            
            if matches and matches[0]['job_id'] == str(proposal.job.id):
                match = matches[0]
                # Convert distance to similarity score (1 - normalized_distance)
                score = 1 - (match['relevance_score'] or 0) if match['relevance_score'] is not None else 0.5
                
                # Generate feedback based on score
                if score >= 0.8:
                    feedback = "Excellent match! Your skills and experience align very well with the job requirements."
                elif score >= 0.6:
                    feedback = "Good match. You have most of the required skills, but there might be some areas for improvement."
                else:
                    feedback = "Fair match. Consider highlighting relevant experience or acquiring additional skills for this role."
                
                ai_feedback = {
                    'score': score,
                    'feedback': feedback,
                    'match_details': match
                }
                
                proposal.ai_suggestion_score = score
                proposal.ai_feedback = feedback
                proposal.save()
                
                return Response(ai_feedback, status=status.HTTP_200_OK)
            else:
                return Response(
                    {'error': 'Could not analyze job match accurately'},
                    status=status.HTTP_400_BAD_REQUEST
                )
                
        except Exception as e:
            return Response(
                {'error': f'Error generating AI suggestion: {str(e)}'},
                status=status.HTTP_500_INTERNAL_SERVER_ERROR
            )